"""Independent technology-capacity traffic model; no writes to input scenarios."""

from collections import Counter
import hashlib
import math
from pathlib import Path

if __package__:
    from . import balance_rrh_assignment as balance
    from .analyze_traffic_load import CATEGORIES, SCENARIOS
else:
    import balance_rrh_assignment as balance
    from analyze_traffic_load import CATEGORIES, SCENARIOS


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output/technology_experiment"
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri")
MODEL = "technology_capacity_weekday_mean_v1"
MIX_RULE = "rw*Residential+(1-rw)*Office; no renormalization"


def capacities():
    """Same formulas/constants as main cb2e222 scripts/s3/calculate_link_capacity.py.

    Single-carrier theoretical downlink estimates, not measured cell throughput.
    LTE: 100 RB, CQI efficiency 5.5547, two MIMO/antenna layers.
    NR: 273 PRB, mu=1, Qm=8, R=948/1024, DL=.75, OH=.14, four layers.
    """
    n_rb, antennas = 100, 2
    x = 2**antennas
    overhead = (4*antennas*20*n_rb + (24-x)*10*n_rb + 6*(24+24+48-x)) / (12*n_rb*7*20)
    lte = n_rb*12*14*1000*5.5547*(1-overhead)*2/1e6
    nr = 8*.75*(948/1024)*(273*12/(1e-3/(14*2**1)))*(1-.14)*4/1e6
    return {"4G": lte, "5G": nr}, overhead


def capacity_technology(technology, synthetic):
    if balance.flag(synthetic):
        return "4G"
    technology = str(technology).strip().upper()
    if technology not in {"4G", "5G"}:
        raise ValueError(f"Unsupported technology for a real RRH: {technology!r}")
    return technology


def validate_settings(rw, ru, ou, xu):
    for name, value in (("rw", rw), ("ru", ru), ("ou", ou), ("xu", xu)):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"--{name} must be finite and within [0, 1]")
    if not any((ru, ou, xu)):
        raise ValueError("At least one utilization multiplier must be positive")


def weekday_profiles(path, rw):
    if not math.isfinite(rw) or not 0 <= rw <= 1:
        raise ValueError("--rw must be within [0, 1]")
    fields = {f"thp_{day}_xu17_{category}" for day in WEEKDAYS for category in ("residential", "office")}
    rows = balance.read_csv(path, fields | {"t_day"})
    if len(rows) != 144:
        raise ValueError("Expected 144 ten-minute samples in the source profiles")
    for i, row in enumerate(rows):
        if not math.isclose(balance.number(row["t_day"], "t_day"), i/144, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Invalid t_day at sample {i}; expected {i/144}. No implicit repair is applied.")
        for field in fields:
            if balance.number(row[field], field) > 1:
                raise ValueError(f"Source profiles must be normalized within [0, 1]: {field}")
    profiles = {category: [math.fsum(float(row[f"thp_{day}_xu17_{suffix}"]) for day in WEEKDAYS)/5
                          for row in rows]
                for category, suffix in (("Residential", "residential"), ("Office", "office"))}
    profiles["Mixed"] = [rw*r+(1-rw)*o for r, o in zip(profiles["Residential"], profiles["Office"])]
    # Deliberately no normalization after either averaging or mixing.
    return [round(i/6, 10) for i in range(144)], profiles


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_source(record, label, path):
    record[f"{label}_input"] = str(path.resolve())
    record[f"{label}_sha256"] = fingerprint(path)


def verify_source(record, label, canonical):
    candidates = [canonical]
    if record.get(f"{label}_input"):
        candidates.append(Path(record[f"{label}_input"]))
    for path in candidates:
        if path.is_file() and fingerprint(path) == record.get(f"{label}_sha256"):
            return path
    raise ValueError(f"Missing or changed {label} input; regenerate this technology experiment")


def model_paths(directory, tag):
    return (directory/f"technology_{tag}_rrhs.csv", directory/f"technology_{tag}_weekday_profiles.csv",
            directory/f"technology_{tag}_model.csv")


def prepare_model(k, s, traffic_path, profiles_path, directory, rw=.5, ru=1., ou=1., xu=1., root=ROOT):
    validate_settings(rw, ru, ou, xu)
    summary_path, links_path, tag = balance.input_paths(k, s, root)
    rrhs, _, _ = balance.load_inputs(summary_path, links_path, k, s)
    traffic = balance.read_csv(traffic_path, {"rrh_id", "latitude", "longitude", "is_synthetic", "traffic_category", "technology"})
    balance.match_traffic(list(rrhs.values()), traffic, s)
    sources = {balance.location(row): row for row in traffic}
    rates, overhead = capacities()
    prepared = []
    for identifier, rrh in sorted(rrhs.items()):
        source = sources[balance.location(rrh)]
        tech = capacity_technology(source["technology"], source["is_synthetic"])
        prepared.append(dict(rrh_id=identifier, traffic_rrh_id=source["rrh_id"], latitude=rrh["latitude"],
            longitude=rrh["longitude"], is_synthetic=rrh["is_synthetic"], traffic_category=source["traffic_category"],
            source_technology=source["technology"], capacity_technology=tech,
            phy_capacity_max_mbps=rates[tech], phy_capacity_max_mbph=rates[tech]*450))
    hours, profiles = weekday_profiles(profiles_path, rw)
    profile_rows = [dict(time_hour=h, Residential=profiles["Residential"][i],
                         Office=profiles["Office"][i], Mixed=profiles["Mixed"][i]) for i, h in enumerate(hours)]
    rrhs_output, profiles_output, model_output = model_paths(directory, tag)
    inputs = dict(summary=summary_path, links=links_path, traffic=traffic_path, source_profiles=profiles_path)
    if any(p.resolve() in {v.resolve() for v in inputs.values()} for p in (rrhs_output, profiles_output, model_output)):
        raise ValueError("Outputs must not overwrite input files")
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(model=MODEL, k=k, s=s, unit="MBph", weekdays=";".join(WEEKDAYS), rw=rw, ru=ru, ou=ou, xu=xu,
        mixed_rule=MIX_RULE, weekday_rule="arithmetic mean of normalized daily inputs; no renormalization",
        synthetic_capacity_rule="all synthetic RRHs use 4G capacity",
        lte_capacity_mbps=rates["4G"], nr_capacity_mbps=rates["5G"], lte_overhead=overhead,
        formula_source="main cb2e222 scripts/s3/calculate_link_capacity.py",
        lte_rb=100, lte_efficiency=5.5547, lte_mimo_layers=2, lte_antenna_layers=2,
        nr_prb=273, nr_numerology=1, nr_qm=8, nr_code_rate=948/1024,
        nr_dl_fraction=.75, nr_overhead=.14, nr_mimo_layers=4)
    for label, path in inputs.items():
        record_source(record, label, path)
    balance.write_csv(rrhs_output, prepared)
    balance.write_csv(profiles_output, profile_rows)
    record_source(record, "rrhs", rrhs_output)
    record_source(record, "profiles", profiles_output)
    balance.write_csv(model_output, [record])
    return rrhs_output, profiles_output, model_output


def load_model(k, s, directory, root=ROOT):
    summary_path, links_path, tag = balance.input_paths(k, s, root)
    rrhs_path, profiles_path, model_path = model_paths(directory, tag)
    records = balance.read_csv(model_path, {"model", "k", "s", "unit", "rw", "ru", "ou", "xu", "mixed_rule"})
    if len(records) != 1:
        raise ValueError("Model parameters must contain one row")
    record = records[0]
    if record["model"] != MODEL or int(record["k"]) != k or int(record["s"]) != s or record["unit"] != "MBph":
        raise ValueError("Technology model does not match requested K/S or schema")
    if record["mixed_rule"] != MIX_RULE or record["weekdays"] != ";".join(WEEKDAYS):
        raise ValueError("Unexpected weekday or mixed-profile model")
    rw, ru, ou, xu = (float(record[x]) for x in ("rw", "ru", "ou", "xu"))
    validate_settings(rw, ru, ou, xu)
    paths = dict(summary=verify_source(record, "summary", summary_path),
                 links=verify_source(record, "links", links_path),
                 traffic=verify_source(record, "traffic", root/"data/processed/scenario_sites_traffic_random.csv"),
                 source_profiles=verify_source(record, "source_profiles", root/"data/input/traffic.csv"),
                 rrhs=verify_source(record, "rrhs", rrhs_path), profiles=verify_source(record, "profiles", profiles_path),
                 model=model_path)
    rrhs, pools, links = balance.load_inputs(paths["summary"], paths["links"], k, s)
    prepared = balance.unique_index(balance.read_csv(paths["rrhs"], {
        "rrh_id", "traffic_rrh_id", "latitude", "longitude", "is_synthetic", "traffic_category",
        "source_technology", "capacity_technology", "phy_capacity_max_mbps", "phy_capacity_max_mbph"}), "rrh_id")
    if set(prepared) != set(rrhs):
        raise ValueError("Capacity table and delay refer to different RRHs")
    traffic = balance.read_csv(paths["traffic"], {"rrh_id", "latitude", "longitude", "is_synthetic", "traffic_category", "technology"})
    balance.match_traffic(list(rrhs.values()), traffic, s)
    source_rows = {balance.location(row): row for row in traffic}
    rates, overhead = capacities()
    if (not math.isclose(float(record["lte_capacity_mbps"]), rates["4G"], rel_tol=1e-12)
            or not math.isclose(float(record["nr_capacity_mbps"]), rates["5G"], rel_tol=1e-12)
            or not math.isclose(float(record["lte_overhead"]), overhead, rel_tol=1e-12)
            or record["synthetic_capacity_rule"] != "all synthetic RRHs use 4G capacity"):
        raise ValueError("Saved capacity assumptions do not match the model")
    for identifier, row in rrhs.items():
        p = prepared[identifier]
        source = source_rows[balance.location(row)]
        tech = capacity_technology(source["technology"], source["is_synthetic"])
        if (balance.location(p) != balance.location(row) or balance.flag(p["is_synthetic"]) != balance.flag(row["is_synthetic"])
                or p["traffic_rrh_id"] != source["rrh_id"] or p["traffic_category"] != source["traffic_category"]
                or p["source_technology"] != source["technology"] or p["capacity_technology"] != tech
                or not math.isclose(float(p["phy_capacity_max_mbps"]), rates[tech], rel_tol=1e-12)
                or not math.isclose(float(p["phy_capacity_max_mbph"]), rates[tech]*450, rel_tol=1e-12)):
            raise ValueError(f"Inconsistent capacity table for {identifier}")
        row.update(p)
    hours, profiles = weekday_profiles(paths["source_profiles"], rw)
    saved = balance.read_csv(paths["profiles"], {"time_hour", *CATEGORIES})
    if len(saved) != len(hours):
        raise ValueError("Incorrect weekday-profile length")
    for i, row in enumerate(saved):
        if (not math.isclose(float(row["time_hour"]), hours[i], abs_tol=1e-9)
                or any(not math.isclose(float(row[c]), profiles[c][i], rel_tol=1e-12, abs_tol=1e-12) for c in CATEGORIES)):
            raise ValueError("Saved weekday profiles do not reproduce the source model")
    return dict(rrhs=rrhs, pools=pools, links=links, profiles=profiles, hours=hours, record=record,
                utilization=dict(zip(CATEGORIES, (ru, ou, xu))), paths=paths, tag=tag)


def category(row, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown traffic scenario")
    return row["traffic_category"] if scenario == "assigned_mix" else "Residential" if scenario == "all_residential" else "Office"


def daily_load(model, assignments, scenario):
    coefficients = {p: Counter() for p in model["pools"]}
    unserved = Counter()
    for identifier, row in model["rrhs"].items():
        c = category(row, scenario)
        scale = float(row["phy_capacity_max_mbph"])*model["utilization"][c]
        target = coefficients[assignments[identifier]] if assignments[identifier] else unserved
        target[c] += scale
    def series(weights):
        return [math.fsum(weights[c]*model["profiles"][c][i] for c in CATEGORIES) for i in range(len(model["hours"]))]
    pools = {p: series(weights) for p, weights in coefficients.items()}
    served = [math.fsum(pools[p][i] for p in pools) for i in range(len(model["hours"]))]
    unmet = series(unserved)
    return dict(pools=pools, served=served, unserved=unmet, offered=[a+b for a, b in zip(served, unmet)])


def demand_at(model, index, scenario):
    return {i: float(row["phy_capacity_max_mbph"])*model["utilization"][category(row, scenario)]
               *model["profiles"][category(row, scenario)][index] for i, row in model["rrhs"].items()}


def run_balancing(model, hour="peak", scenario="assigned_mix"):
    rrhs, pools, links = (model[x] for x in ("rrhs", "pools", "links"))
    assignments = {"delay": {i: row["best_feasible_bbu_pool"] for i, row in rrhs.items()}}
    baseline = daily_load(model, assignments["delay"], scenario)
    index = balance.select_time(hour, model["hours"], baseline["offered"])
    loads = demand_at(model, index, scenario)
    stages, orders = {}, {}
    assignments["count"], stages["count"], orders["count"] = balance.balance_by_count(rrhs, pools, links)
    assignments["load"], stages["load"], orders["load"] = balance.balance_by_load(rrhs, pools, links, loads)
    daily = {m: daily_load(model, assigned, scenario) for m, assigned in assignments.items()}
    for m in daily:
        if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-7) for a, b in zip(baseline["offered"], daily[m]["offered"])):
            raise RuntimeError("Network demand not conserved")
    return dict(assignments=assignments, stages=stages, orders=orders, loads=loads, daily=daily,
                hour=model["hours"][index], scenario=scenario, index=index)


def experiment_suffix(hour, scenario):
    return balance.hour_tag(hour) + (f"_{scenario}" if scenario != "assigned_mix" else "")


def assignment_rows(model, run):
    rows = []
    for identifier, rrh in sorted(model["rrhs"].items()):
        row = {key: rrh[key] for key in ("rrh_id", "traffic_rrh_id", "latitude", "longitude", "is_synthetic",
               "traffic_category", "source_technology", "capacity_technology", "phy_capacity_max_mbph")}
        row.update(effective_traffic_category=category(rrh, run["scenario"]), load_mbph=run["loads"][identifier],
                   service_status=rrh["service_status"], feasible_pool_count=rrh["feasible_pool_count"])
        for method, assigned in run["assignments"].items():
            pool = assigned[identifier]
            link = model["links"][identifier, pool] if pool else None
            row[f"{method}_bbu_pool"] = pool
            row[f"{method}_distance_km"] = link["distance_km"] if link else ""
            row[f"{method}_rtt_us"] = link["rtt_us"] if link else ""
            if method != "delay":
                row[f"{method}_changed"] = pool != run["assignments"]["delay"][identifier]
                row[f"{method}_stage"] = run["stages"][method][identifier]
                row[f"{method}_order"] = run["orders"][method][identifier]
        rows.append(row)
    return rows


def pool_rows(model, run):
    rows = []
    for pool in model["pools"]:
        row = dict(bbu_pool=pool)
        for method, assigned in run["assignments"].items():
            row[f"{method}_rrh_count"] = sum(p == pool for p in assigned.values())
            row[f"{method}_load_mbph"] = math.fsum(run["loads"][i] for i, p in assigned.items() if p == pool)
        rows.append(row)
    return rows


def parameter_record(model, run, requested_hour, paths):
    record = dict(model=MODEL, k=model["record"]["k"], s=model["record"]["s"], requested_hour=requested_hour,
        analysis_hour=run["hour"], scenario=run["scenario"], unit="MBph", peak_rule="maximum total offered network demand",
        offered_load_mbph=math.fsum(run["loads"].values()),
        unserved_load_mbph=math.fsum(run["loads"][i] for i, r in model["rrhs"].items() if r["service_status"] == "unserved"))
    for label, path in paths.items():
        record_source(record, label, path)
    return record
