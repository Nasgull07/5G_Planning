#!/usr/bin/env python3
"""Compare saved delay, RRH-count and traffic-load assignments in one HTML."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import mean, pstdev

if __package__:
    from . import balance_rrh_assignment as balance
    from .analyze_traffic_load import aggregate_load, html_table, load_profiles
else:
    import balance_rrh_assignment as balance
    from analyze_traffic_load import aggregate_load, html_table, load_profiles


ROOT = Path(__file__).resolve().parent.parent
METHODS = {"delay": "Delay only", "count": "RRH count balancing", "load": "Traffic load balancing"}
COLORS = ("#245b96", "#e68a2e", "#278867")


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-8)


def metadata_file(directory, tag, hour, scenario):
    candidates = []
    for path in sorted(directory.glob(f"balance_{tag}_load_*_parameters.csv")):
        rows = balance.read_csv(path, {"requested_hour", "analysis_hour", "scenario"})
        if len(rows) != 1:
            raise ValueError(f"{path.name}: parameters CSV must contain exactly one row")
        row = rows[0]
        if row["scenario"] != scenario:
            continue
        if hour == "peak":
            matches = row["requested_hour"] == "peak"
        else:
            value = balance.number(hour, "Hour")
            if value >= 24:
                raise ValueError("Hour must be within [0, 24)")
            matches = close(row["analysis_hour"], value)
        if matches:
            candidates.append((path, row))
    if not candidates:
        raise FileNotFoundError(
            f"No saved load-balancing experiment for {tag}, scenario={scenario}, hour={hour}. "
            "Run balance_rrh_assignment.py --method load for this case first."
        )
    if len(candidates) != 1:
        raise ValueError("Several load experiments match; choose a specific --hour or --input-dir")
    return candidates[0]


def verified_source(record, label, canonical):
    expected = record.get(f"{label}_sha256", "")
    if len(expected) != 64:
        raise ValueError(f"Missing or invalid {label} SHA-256 in load parameters")
    paths = [canonical]
    if record.get(f"{label}_input"):
        paths.append(Path(record[f"{label}_input"]))
    for path in paths:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            return path
    raise ValueError(
        f"{label} input is missing or its fingerprint differs from the saved load experiment. "
        "Restore the matching input or rerun load balancing."
    )


def validate_assignments(path, rrhs, pools, links, method, loads, effective):
    rows = balance.read_csv(path, {
        "rrh_id", "latitude", "longitude", "is_synthetic", "delay_bbu_pool", "balanced_bbu_pool",
        "delay_distance_km", "balanced_distance_km", "delay_rtt_us", "balanced_rtt_us",
        "feasible_pool_count", "service_status", "changed_assignment", "assignment_stage", "assignment_order",
    })
    indexed = balance.unique_index(rows, "rrh_id")
    if set(indexed) != set(rrhs):
        raise ValueError(f"{path.name}: RRH set differs from the delay scenario")
    assignments, stages, orders = {}, {}, {}
    for identifier, row in indexed.items():
        source = rrhs[identifier]
        original = source["best_feasible_bbu_pool"]
        target = row["balanced_bbu_pool"]
        n_options = int(source["feasible_pool_count"])
        expected_stage = "unserved" if not n_options else "fixed" if n_options == 1 else method
        if (balance.location(row) != balance.location(source)
                or balance.flag(row["is_synthetic"]) != balance.flag(source["is_synthetic"])
                or row["delay_bbu_pool"] != original
                or row["service_status"] != source["service_status"]
                or int(row["feasible_pool_count"]) != n_options
                or row["assignment_stage"] != expected_stage
                or balance.flag(row["changed_assignment"]) != (target != original)):
            raise ValueError(f"{path.name}: inconsistent reference or status for {identifier}")
        if n_options:
            if target not in pools or not balance.flag(links[identifier, target]["is_feasible"]):
                raise ValueError(f"{path.name}: infeasible assignment for {identifier}")
            if n_options == 1 and target != original:
                raise ValueError(f"{path.name}: forced assignment changed for {identifier}")
            for prefix, pool in (("delay", original), ("balanced", target)):
                for field in ("distance_km", "rtt_us"):
                    if not close(balance.number(row[f"{prefix}_{field}"], field), links[identifier, pool][field]):
                        raise ValueError(f"{path.name}: stale {field} for {identifier}")
            orders[identifier] = int(row["assignment_order"])
        else:
            if target or any(row[f"{prefix}_{field}"] for prefix in ("delay", "balanced")
                             for field in ("distance_km", "rtt_us")) or row["assignment_order"]:
                raise ValueError(f"{path.name}: unserved RRH has an assignment")
            orders[identifier] = ""
        if method == "load":
            required = {"traffic_rrh_id", "traffic_category", "effective_traffic_category", "load_mbph"}
            if not required.issubset(row):
                raise ValueError(f"{path.name}: missing traffic columns")
            if (row["traffic_rrh_id"] != source["traffic_rrh_id"]
                    or row["traffic_category"] != source["traffic_category"]
                    or row["effective_traffic_category"] != effective[identifier]
                    or not close(balance.number(row["load_mbph"], "RRH load"), loads[identifier])):
                raise ValueError(f"{path.name}: traffic assumptions differ for {identifier}")
        assignments[identifier], stages[identifier] = target, row["assignment_stage"]
    sequence = [order for order in orders.values() if order != ""]
    if sorted(sequence) != list(range(1, len(sequence)+1)):
        raise ValueError(f"{path.name}: assignment order is not unique and contiguous")
    fixed = [orders[i] for i in rrhs if stages[i] == "fixed"]
    movable = [orders[i] for i in rrhs if stages[i] in {"count", "load"}]
    if fixed and movable and max(fixed) >= min(movable):
        raise ValueError(f"{path.name}: mandatory assignments were not processed first")
    details, expected_summary = balance.result_tables(rrhs, pools, links, assignments, stages, orders)
    if method == "load":
        balance.add_load_results(details, expected_summary, rrhs, loads, effective)
    return assignments, expected_summary


def validate_summary(path, expected):
    rows = balance.read_csv(path, set(expected[0]))
    indexed = balance.unique_index(rows, "bbu_pool")
    if set(indexed) != {row["bbu_pool"] for row in expected}:
        raise ValueError(f"{path.name}: pool set differs from the experiment")
    for row in expected:
        for field, value in row.items():
            if field != "bbu_pool":
                actual = indexed[row["bbu_pool"]][field]
                if (isinstance(value, int) and int(actual) != value) or not close(actual, value):
                    raise ValueError(f"{path.name}: inconsistent {field} for {row['bbu_pool']}")


def load_experiment(k, s, hour, scenario, directory, root=ROOT):
    summary, links_path, tag = balance.input_paths(k, s, root)
    params_path, record = metadata_file(directory, tag, hour, scenario)
    if (record.get("method") != "load" or int(record.get("k", -1)) != k
            or int(record.get("s", -1)) != s or record.get("unit") != "MBph"):
        raise ValueError("Saved load parameters do not match K/S, method or unit")
    sources = dict(summary=verified_source(record, "summary", summary),
                   links=verified_source(record, "links", links_path),
                   traffic=verified_source(record, "traffic", root/"data/processed/scenario_sites_traffic_random.csv"),
                   profiles=verified_source(record, "profiles", root/"data/input/traffic.csv"))
    rrhs, pools, links = balance.load_inputs(sources["summary"], sources["links"], k, s)
    args = argparse.Namespace(rpm=float(record["rpm"]), opm=float(record["opm"]), xpm=float(record["xpm"]),
        rw=float(record["rw"]), day=record["day"], hour=record["requested_hour"], scenario=scenario,
        synthetic_count=s, traffic=sources["traffic"], profiles=sources["profiles"])
    if scenario not in balance.SCENARIOS:
        raise ValueError("Unknown traffic scenario")
    loads, effective, selected_hour, columns = balance.prepare_loads(rrhs, pools, args)
    if (not close(selected_hour, record["analysis_hour"])
            or columns != (record["residential_profile"], record["office_profile"])
            or record["mixed_profile"] != "rw*Residential+(1-rw)*Office; normalized to peak 1"
            or not close(math.fsum(loads.values()), record["offered_load_mbph"])
            or not close(math.fsum(loads[i] for i, r in rrhs.items() if r["service_status"] == "unserved"),
                         record["unserved_load_mbph"])):
        raise ValueError("Saved parameters do not reproduce the load experiment")
    suffix = "load_" + balance.hour_tag(selected_hour)
    if scenario != "assigned_mix":
        suffix += "_" + scenario
    if params_path.name != f"balance_{tag}_{suffix}_parameters.csv":
        raise ValueError("Parameters filename does not match the recorded experiment")
    assignments = {"delay": {i: row["best_feasible_bbu_pool"] for i, row in rrhs.items()}}
    for method, stem in (("count", "count"), ("load", suffix)):
        path = directory / f"rrh_balance_{tag}_{stem}_assignments.csv"
        pool_path = directory / f"bbu_balance_{tag}_{stem}_summary.csv"
        assignments[method], expected = validate_assignments(path, rrhs, pools, links, method, loads, effective)
        validate_summary(pool_path, expected)
        sources[f"{method}_assignments"], sources[f"{method}_summary"] = path, pool_path
    sources["parameters"] = params_path
    hours, profiles, _ = load_profiles(sources["profiles"], args.day, args.rw)
    peaks = dict(zip(balance.CATEGORIES, (args.rpm, args.opm, args.xpm)))
    daily = {}
    for method in METHODS:
        static_rrhs = {i: dict(row, best_feasible_bbu_pool=assignments[method][i]) for i, row in rrhs.items()}
        daily[method] = aggregate_load(static_rrhs, pools, profiles, peaks)[0][scenario]
    for method in METHODS:
        for scope in ("offered", "served", "unserved"):
            if not all(close(a, b) for a, b in zip(daily["delay"][scope], daily[method][scope])):
                raise ValueError("Traffic conservation failed across static assignments")
    return dict(rrhs=rrhs, pools=pools, links=links, assignments=assignments, loads=loads,
                record=record, hour=selected_hour, hours=hours, daily=daily, sources=sources,
                tag=tag, suffix=suffix, effective=effective)


def method_metrics(experiment):
    rrhs, pools, links = (experiment[key] for key in ("rrhs", "pools", "links"))
    metrics, counts, loads = {}, {}, {}
    for method, assigned in experiment["assignments"].items():
        counts[method] = {p: sum(pool == p for pool in assigned.values()) for p in pools}
        loads[method] = {p: math.fsum(experiment["loads"][i] for i, pool in assigned.items() if pool == p) for p in pools}
        distances = [float(links[i, pool]["distance_km"]) for i, pool in assigned.items() if pool]
        rtts = [float(links[i, pool]["rtt_us"]) for i, pool in assigned.items() if pool]
        c, w = list(counts[method].values()), list(loads[method].values())
        c_mean, w_mean = mean(c), mean(w)
        metrics[method] = dict(served=len(distances), unserved=len(rrhs)-len(distances),
            changed=sum(pool != experiment["assignments"]["delay"][i] for i, pool in assigned.items()),
            count_min=min(c), count_mean=c_mean, count_max=max(c), count_std=pstdev(c),
            count_cv=pstdev(c)/c_mean if c_mean else 0,
            load_mean=w_mean, load_max=max(w), load_std=pstdev(w), load_cv=pstdev(w)/w_mean if w_mean else 0,
            distance_mean=mean(distances) if distances else None, distance_max=max(distances) if distances else None,
            rtt_mean=mean(rtts) if rtts else None, rtt_max=max(rtts) if rtts else None,
            distances=distances)
    return metrics, counts, loads


def distance_histograms(metrics, width):
    width = balance.number(width, "Distance-bin width")
    if width <= 0:
        raise ValueError("Distance-bin width must be positive")
    maximum = max((d for m in metrics.values() for d in m["distances"]), default=0)
    n = max(1, math.ceil(maximum/width))
    if n > 1000:
        raise ValueError("Too many distance bins; increase --bin-km")
    bins = {m: [0]*n for m in metrics}
    for method, data in metrics.items():
        for d in data["distances"]:
            bins[method][min(int(d/width), n-1)] += 1
    labels = [f"[{i*width:g}, {(i+1)*width:g}{']' if i == n-1 else ')'}" for i in range(n)]
    return labels, bins


def plot_charts(experiment, metrics, counts, loads, bin_width):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    charts = {}
    def save(name, fig):
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        plt.close(fig)
        charts[name] = "<div class='chart'><svg" + buffer.getvalue().split("<svg", 1)[1] + "</div>"
    def grouped(name, labels, values, ylabel, title, integer=False):
        fig, ax = plt.subplots(figsize=(max(11, len(labels)*.4), 4))
        for j, ((method, label), color) in enumerate(zip(METHODS.items(), COLORS)):
            ax.bar([i+(j-1)*.25 for i in range(len(labels))], values[method], width=.25, label=label, color=color)
        ax.set_xticks(range(len(labels)), labels, rotation=60 if len(labels)>8 else 0, ha="right" if len(labels)>8 else "center")
        ax.set(ylabel=ylabel)
        ax.set_title(title, pad=50)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3)
        ax.grid(axis="y", alpha=.2)
        if integer:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        save(name, fig)
    pools = experiment["pools"]
    hour = experiment["hour"]
    time_label = f"{int(hour):02d}:{round((hour % 1)*60):02d}"
    grouped("counts", pools, {m: list(counts[m].values()) for m in METHODS}, "Number of RRHs",
            "RRHs per BBU Pool", integer=True)
    grouped("loads", pools, {m: list(loads[m].values()) for m in METHODS}, "Load (MBph)",
            f"Load per BBU Pool · common analysis time {time_label}")
    labels, bins = distance_histograms(metrics, bin_width)
    grouped("distances", labels, bins, "Number of served RRHs", "RRH-to-assigned-pool distance (km)", integer=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(list(METHODS.values()), [metrics[m]["load_mean"] for m in METHODS], color=COLORS)
    ax.set(title="Mean required processing load per BBU Pool", ylabel="Mean load (MBph)")
    ax.grid(axis="y", alpha=.2)
    save("mean", fig)
    hours = experiment["hours"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for (method, label), color in zip(METHODS.items(), COLORS):
        values = [max(experiment["daily"][method]["pools"][p][i] for p in pools) for i in range(len(hours))]
        ax.plot(hours+[24], values+[values[0]], color=color, label=label)
    ax.axvline(hour, color="#777", linestyle=":", label="Design hour")
    ax.set(title="Maximum pool load during the day · static assignments", xlabel="Time (h)", ylabel="Load (MBph)", xlim=(0, 24))
    ax.grid(alpha=.2); ax.legend()
    save("daily", fig)
    return charts


def display(value):
    if value is None:
        return "N/A"
    return str(value) if isinstance(value, int) else f"{value:,.4f}"


def build_report(experiment, bin_width):
    metrics, counts, loads = method_metrics(experiment)
    charts = plot_charts(experiment, metrics, counts, loads, bin_width)
    labels = [("served", "Served RRHs"), ("unserved", "Unserved RRHs"), ("changed", "Changed vs delay"),
        ("count_min", "Minimum RRHs per pool"), ("count_mean", "Mean RRHs per pool"),
        ("count_max", "Maximum RRHs per pool"), ("count_std", "RRH-count standard deviation"),
        ("count_cv", "RRH-count coefficient of variation"), ("load_mean", "Mean load per pool (MBph)"),
        ("load_max", "Maximum pool load (MBph)"), ("load_std", "Pool-load standard deviation (MBph)"),
        ("load_cv", "Pool-load coefficient of variation"), ("distance_mean", "Mean assigned distance (km)"),
        ("distance_max", "Maximum assigned distance (km)"), ("rtt_mean", "Mean RTT (µs)"), ("rtt_max", "Maximum RTT (µs)")]
    global_table = html_table(["Metric", *METHODS.values()],
                             [(label, *[display(metrics[m][field]) for m in METHODS]) for field, label in labels])
    pool_table = html_table(["Pool", *[f"{label} · RRHs" for label in METHODS.values()],
                            *[f"{label} · MBph" for label in METHODS.values()]],
                           [(p, *[counts[m][p] for m in METHODS], *[display(loads[m][p]) for m in METHODS]) for p in experiment["pools"]])
    daily_rows = []
    for h in (8, 15, 21):
        index = experiment["hours"].index(h)
        for method, label in METHODS.items():
            values = [experiment["daily"][method]["pools"][p][index] for p in experiment["pools"]]
            average = mean(values)
            daily_rows.append((f"{h:02d}:00", label, display(average), display(max(values)),
                               display(pstdev(values)), display(pstdev(values)/average if average else 0)))
    daily_table = html_table(["Time", "Static assignment", "Mean MBph", "Max MBph", "Std MBph", "CV"], daily_rows)
    details = html_table(["RRH", "Traffic source ID", "Effective category", "Load (MBph)", *METHODS.values()],
        [(i, row["traffic_rrh_id"], experiment["effective"][i], display(experiment["loads"][i]),
          *[experiment["assignments"][m][i] or "Unserved" for m in METHODS]) for i, row in sorted(experiment["rrhs"].items())])
    record = experiment["record"]
    settings = html_table(["Parameter", "Value"], [
        ("K / S", f"{record['k']} / {record['s']}"), ("Traffic scenario", record["scenario"]),
        ("Design hour", f"{experiment['hour']:.10g}"), ("Requested hour", record["requested_hour"]),
        ("Profile day", record["day"]), ("Assumed peaks · rpm / opm / xpm (MBph)", f"{record['rpm']} / {record['opm']} / {record['xpm']}"),
        ("Residential weight in Mixed", record["rw"]),
        ("Residential / office profiles", f"{record['residential_profile']} / {record['office_profile']}"),
        ("Mixed profile", record["mixed_profile"]), ("Distance-bin width (km)", bin_width)])
    sources = html_table(["Input", "SHA-256"],
        [(str(p.resolve()), hashlib.sha256(p.read_bytes()).hexdigest()) for p in experiment["sources"].values()])
    row_count = len(experiment["rrhs"])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Balancing comparison · {experiment['tag']}</title>
<style>body{{font:16px system-ui;color:#203047;max-width:1300px;margin:30px auto;padding:0 20px}}
h1,h2{{color:#163b65}}section{{margin:35px 0}}.scroll,.chart{{overflow-x:auto}}
.chart svg{{width:100%;height:auto;min-width:650px}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}th{{background:#edf3f9}}
td{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:bold}}</style>
<h1>Balancing comparison · {experiment['tag']}</h1>
<p>{row_count} RRHs; the same pools, feasible links, demand model and design hour are used for all three methods.
This report reads saved results and does not rerun either balancing algorithm.</p>
<section><h2>Experiment assumptions</h2>{settings}
<p>Peak loads are simulation assumptions, not measured traffic. Units are MBph.
The load parameters and input fingerprints were checked before comparison.</p>
<details><summary>Input files and fingerprints</summary>{sources}</details></section>
<section><h2>Comparison at the design hour</h2>{global_table}
<p>Count and load statistics include every pool, including empty ones. Standard deviations are population
values. Distance and RTT statistics include served RRHs only; N/A means no served RRHs.
Both balance methods are greedy heuristics, not globally optimal solutions.</p></section>
<section><h2>RRHs and load per BBU Pool</h2>{charts['counts']}{charts['loads']}{pool_table}</section>
<section><h2>Assigned-distance distribution</h2>{charts['distances']}
<p>Bins are left-inclusive and right-exclusive, except the final bin, which includes its right endpoint.
All served RRHs are counted, including zero-distance links. Unserved RRHs are excluded.</p></section>
<section><h2>Mean processing requirement</h2>{charts['mean']}
<p>The mean is expected to be identical across methods: total served demand and the number of pools
are unchanged. Maximum load, standard deviation and CV reveal how demand is distributed.
Required load is not installed capacity; no processing-card size or pool capacity ceiling is assumed.</p></section>
<section><h2>Fixed assignments evaluated over 24 hours</h2>{charts['daily']}{daily_table}
<p>Each method keeps its saved assignment for the entire day. This is not an hourly reassignment simulation.
Network offered, served and unserved demand are conserved across methods at every sample.
The curves close periodically at 24:00 for display only; statistics use original samples.</p></section>
<section><h2>RRH assignment details</h2><details><summary>All {row_count} RRHs</summary>{details}</details></section></html>''', metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", "--k-pools", type=int, required=True)
    parser.add_argument("-s", "--synthetic-count", type=int, default=0)
    parser.add_argument("--hour", default="peak", help="Saved load experiment: peak or decimal analysis hour")
    parser.add_argument("--scenario", choices=tuple(balance.SCENARIOS), default="assigned_mix")
    parser.add_argument("--input-dir", type=Path, default=ROOT/"output/balancing")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"output/balancing")
    parser.add_argument("--bin-km", type=float, default=1)
    args = parser.parse_args()
    try:
        experiment = load_experiment(args.k_pools, args.synthetic_count, args.hour, args.scenario, args.input_dir)
        page, metrics = build_report(experiment, args.bin_km)
        output = args.output_dir / f"balancing_{experiment['tag']}_{experiment['suffix']}_comparison.html"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output.write_text(page, encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    print(f"Report: {output}")
    print(f"Analysis hour: {experiment['hour']:.6g} | RRHs: {len(experiment['rrhs'])}")
    for method, label in METHODS.items():
        m = metrics[method]
        print(f"{label}: served={m['served']}, changed={m['changed']}, "
              f"load CV={m['load_cv']:.6f}, max load={m['load_max']:.6f} MBph")


if __name__ == "__main__":
    main()
