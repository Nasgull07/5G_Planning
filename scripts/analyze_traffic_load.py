#!/usr/bin/env python3
"""Build the 24-hour traffic-load baseline using existing delay assignments."""

import argparse
from collections import Counter
import csv
import hashlib
import html
import io
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ("Residential", "Office", "Mixed")
SCENARIOS = {"assigned_mix": "Assigned traffic mix", "all_residential": "All residential",
             "all_office": "All office"}
COLORS = ("#245b96", "#e68a2e", "#278867")


def number(value, label):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return value


def flag(value):
    value = str(value).strip().lower()
    if value not in {"true", "false", "1", "0", "t", "f"}:
        raise ValueError(f"Invalid boolean: {value!r}")
    return value in {"true", "1", "t"}


def read_csv(path, required):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    return rows


def location(row):
    lat, lon = float(row["latitude"]), float(row["longitude"])
    if not (math.isfinite(lat) and math.isfinite(lon)
            and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid RRH coordinates")
    return round(lat, 8), round(lon, 8)


def unique_index(rows, key):
    indexed = {}
    for row in rows:
        identifier = row[key]
        if not identifier.strip() or identifier in indexed:
            raise ValueError(f"Empty or duplicate {key}: {identifier!r}")
        indexed[identifier] = row
    return indexed


def match_traffic(summaries, traffic, s):
    """Use a validated bijection of coordinates, not a nearest-neighbor join.

    K-Medoids renumbers RRHs. Original IDs remain available as traffic_rrh_id.
    Quantization matches the eight decimal places of the scenario generator.
    """
    rrhs = unique_index(summaries, "rrh_id")
    unique_index(traffic, "rrh_id")
    traffic_locations, summary_locations = {}, set()
    for row in traffic:
        point = location(row)
        if point in traffic_locations:
            raise ValueError("Traffic coordinates are not unique at 8 decimal places")
        if row["traffic_category"] not in CATEGORIES:
            raise ValueError(f"Unknown traffic category: {row['traffic_category']}")
        traffic_locations[point] = row
    for row in summaries:
        point = location(row)
        if point in summary_locations:
            raise ValueError("Delay coordinates are not unique at 8 decimal places")
        summary_locations.add(point)
    if summary_locations != set(traffic_locations) or len(summaries) != len(traffic):
        raise ValueError("Traffic and delay refer to different RRH scenarios")
    for row in summaries:
        source = traffic_locations[location(row)]
        if flag(row["is_synthetic"]) != flag(source["is_synthetic"]):
            raise ValueError("Traffic and delay disagree on real/synthetic origin")
        row["traffic_category"] = source["traffic_category"]
        row["traffic_rrh_id"] = source["rrh_id"]
    if sum(flag(row["is_synthetic"]) for row in summaries) != s:
        raise ValueError("S does not match the RRH scenario")
    return rrhs


def validate_links(rrhs, links, k):
    pools = sorted({row["bbu_pool"] for row in links})
    if len(pools) != k or "" in pools:
        raise ValueError("K does not match the pool IDs in the links CSV")
    pairs = {}
    for row in links:
        pair = row["rrh_id"], row["bbu_pool"]
        if pair[0] not in rrhs or pair in pairs:
            raise ValueError(f"Unknown or duplicate RRH/pool link: {pair}")
        number(row["rtt_us"], "RTT")
        flag(row["is_feasible"])
        flag(row["is_best_feasible"])
        pairs[pair] = row
    if len(pairs) != len(rrhs) * k:
        raise ValueError("Incomplete RRH/pool link matrix")
    for identifier, row in rrhs.items():
        options = {pool for pool in pools if flag(pairs[identifier, pool]["is_feasible"])}
        selected = {pool for pool in pools if flag(pairs[identifier, pool]["is_best_feasible"])}
        declared = [p for p in row["feasible_pools"].split(";") if p]
        best = row["best_feasible_bbu_pool"]
        if (row["service_status"] != ("served" if options else "unserved")
                or int(row["feasible_pool_count"]) != len(options)
                or set(declared) != options or len(declared) != len(options)
                or (options and best not in options) or (not options and best)
                or selected != ({best} if best else set())):
            raise ValueError(f"Summary and links disagree for {identifier}")
        if best and not math.isclose(float(pairs[identifier, best]["rtt_us"]),
                                     min(float(pairs[identifier, p]["rtt_us"]) for p in options)):
            raise ValueError(f"Selected pool is not minimum-delay for {identifier}")
    return pools


def normalized(values):
    values = [number(v, "Profile value") for v in values]
    peak = max(values)
    if peak <= 0:
        raise ValueError("A profile must have a positive peak")
    return [value / peak for value in values]


def make_profiles(residential, office, rw):
    if not math.isfinite(rw) or not 0 <= rw <= 1:
        raise ValueError("--rw must be between 0 and 1")
    if not residential or len(residential) != len(office):
        raise ValueError("Residential and office profiles must have the same nonzero length")
    residential, office = normalized(residential), normalized(office)
    mixed = normalized([rw * r + (1 - rw) * o for r, o in zip(residential, office)])
    return dict(zip(CATEGORIES, (residential, office, mixed)))


def load_profiles(path, day, rw):
    residential = f"thp_{day}_xu17_residential"
    office = f"thp_{day}_xu17_office"
    rows = read_csv(path, {"t_day", residential, office})
    days = [number(row["t_day"], "t_day") for row in rows]
    if len(days) < 2 or days[0] != 0 or days[-1] >= 1:
        raise ValueError("Profile times must start at 0 and cover one day without a duplicated endpoint")
    step = days[1] - days[0]
    if (step <= 0 or not math.isclose(step * len(days), 1, abs_tol=1e-8)
            or any(not math.isclose(b-a, step, abs_tol=1e-8) for a, b in zip(days, days[1:]))):
        raise ValueError("Profile times must be strictly increasing and uniformly cover 24 hours")
    hours = [round(day * 24, 10) for day in days]
    for hour in (8, 15, 21):
        if hour not in hours:
            raise ValueError(f"Profiles must contain a sample at {hour:02d}:00")
    return hours, make_profiles([row[residential] for row in rows],
                               [row[office] for row in rows], rw), (residential, office)


def aggregate_load(rrhs, pools, profiles, peaks):
    if set(peaks) != set(CATEGORIES):
        raise ValueError("A peak is required for each traffic category")
    peaks = {category: number(value, "Peak MBph") for category, value in peaks.items()}
    if not any(peaks.values()):
        raise ValueError("At least one peak must be positive")
    n_times = len(profiles["Residential"])
    result, counts = {}, {}
    for scenario in SCENARIOS:
        allocated = {pool: Counter() for pool in pools}
        unserved = Counter()
        for rrh in rrhs.values():
            category = (rrh["traffic_category"] if scenario == "assigned_mix" else
                        "Residential" if scenario == "all_residential" else "Office")
            target = allocated[rrh["best_feasible_bbu_pool"]] if rrh["best_feasible_bbu_pool"] else unserved
            target[category] += 1
        def series(counter):
            values = [math.fsum(counter[c] * peaks[c] * profiles[c][i] for c in CATEGORIES)
                      for i in range(n_times)]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Load overflow: reduce peak values")
            return values
        per_pool = {pool: series(counter) for pool, counter in allocated.items()}
        served_load = [math.fsum(per_pool[pool][i] for pool in pools) for i in range(n_times)]
        unserved_load = series(unserved)
        offered_load = [a+b for a, b in zip(served_load, unserved_load)]
        if not all(math.isfinite(v) for v in offered_load):
            raise ValueError("Network load overflow: reduce peak values")
        result[scenario] = dict(pools=per_pool, served=served_load,
                                unserved=unserved_load, offered=offered_load)
        counts[scenario] = dict(pools={p: sum(c.values()) for p, c in allocated.items()},
                                unserved=sum(unserved.values()))
    return result, counts


def csv_records(hours, loads, counts):
    for scenario, data in loads.items():
        for i, hour in enumerate(hours):
            for pool, values in data["pools"].items():
                yield dict(scenario=scenario, time_hour=hour, scope="pool", bbu_pool=pool,
                           rrh_count=counts[scenario]["pools"][pool], load_mbph=values[i])
            if counts[scenario]["unserved"]:
                yield dict(scenario=scenario, time_hour=hour, scope="unserved", bbu_pool="",
                           rrh_count=counts[scenario]["unserved"], load_mbph=data["unserved"][i])


def html_table(headers, rows):
    def cells(tag, values):
        return "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)
    return ("<div class='scroll'><table><thead><tr>" + cells("th", headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + cells("td", row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def build_report(hours, profiles, peaks, loads, counts, rrhs, pools, args, inputs, columns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = []
    def save(fig):
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        plt.close(fig)
        figures.append("<div class='chart'><svg" + buffer.getvalue().split("<svg", 1)[1] + "</div>")
    def day_series(values):
        return hours + [24.0], list(values) + [values[0]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for c, color in zip(CATEGORIES, COLORS):
        axes[0].plot(*day_series(profiles[c]), label=c, color=color)
        axes[1].plot(*day_series([peaks[c]*v for v in profiles[c]]), label=c, color=color)
    for ax in axes:
        ax.set(xlabel="Time (h)", xlim=(0, 24)); ax.grid(alpha=.25); ax.legend()
    axes[0].set(title="Normalized daily traffic profiles", ylabel="Normalized load")
    axes[1].set(title="Per-RRH demand · assumed peaks", ylabel="Load (MBph)")
    save(fig)
    baseline = loads["assigned_mix"]
    peak_i = max(range(len(hours)), key=lambda i: baseline["offered"][i])
    for hour in (8, 15, 21):
        i = hours.index(hour)
        fig, ax = plt.subplots(figsize=(max(10, len(pools)*.4), 4))
        ax.bar(pools, [baseline["pools"][p][i] for p in pools], color=COLORS[0])
        ax.set(title=f"Delay assignment · pool load at {hour:02d}:00", ylabel="Load (MBph)", xlabel="BBU Pool")
        ax.tick_params(axis="x", labelrotation=60); ax.grid(axis="y", alpha=.2)
        save(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    for (scenario, label), color in zip(SCENARIOS.items(), COLORS):
        ax.plot(*day_series(loads[scenario]["offered"]), label=label, color=color)
    if counts["assigned_mix"]["unserved"]:
        ax.plot(*day_series(baseline["served"]), "--", color="black", label="Assigned mix · served demand")
    ax.axvline(hours[peak_i], color="#777", linestyle=":", label="Assigned-mix peak")
    ax.set(title="Overall network demand during the day", xlabel="Time (h)", ylabel="Offered load (MBph)", xlim=(0, 24))
    ax.grid(alpha=.25); ax.legend(); save(fig)
    fig, ax = plt.subplots(figsize=(max(10, len(pools)*.4), 4))
    for j, ((scenario, label), color) in enumerate(zip(SCENARIOS.items(), COLORS)):
        ax.bar([i+(j-1)*.25 for i in range(len(pools))],
               [loads[scenario]["pools"][p][peak_i] for p in pools], width=.25, label=label, color=color)
    ax.set_xticks(range(len(pools)), pools, rotation=60, ha="right")
    peak_time = f"{int(hours[peak_i]):02d}:{round((hours[peak_i] % 1)*60):02d}"
    ax.set_title(f"Traffic composition comparison · assigned-mix peak at {peak_time}", pad=48)
    ax.set(ylabel="Load (MBph)", xlabel="BBU Pool")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3); save(fig)
    category_counts = Counter(row["traffic_category"] for row in rrhs.values())
    settings = html_table(["Parameter", "Value"], [
        ("K / synthetic RRHs", f"{args.k_pools} / {args.synthetic_count}"),
        ("Real / synthetic RRHs", f"{len(rrhs)-args.synthetic_count} / {args.synthetic_count}"),
        ("Residential / Office / Mixed RRHs", " / ".join(str(category_counts[c]) for c in CATEGORIES)),
        ("Served / unserved RRHs", f"{len(rrhs)-counts['assigned_mix']['unserved']} / {counts['assigned_mix']['unserved']}"),
        ("Assumed peaks: rpm / opm / xpm (MBph)", " / ".join(str(peaks[c]) for c in CATEGORIES)),
        ("Residential mixture weight (rw)", args.rw), ("Residential profile", columns[0]),
        ("Office profile", columns[1]), ("Mixed profile", "rw × Residential + (1-rw) × Office; normalized to peak 1"),
        ("Time step (minutes)", f"{(hours[1]-hours[0])*60:.6g}"),
        ("Assigned-mix offered-demand peak", f"{peak_time} · {baseline['offered'][peak_i]:.3f} MBph"),
        ("RRH correspondence", "Unique coordinates rounded to 8 decimal places; origin checked")])
    sources = html_table(["Input", "SHA-256"],
                         [(str(p.resolve()), hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs])
    pool_table = html_table(["Pool", "RRHs", "08:00 (MBph)", "15:00 (MBph)", "21:00 (MBph)", "Peak time (MBph)"],
        [(p, counts["assigned_mix"]["pools"][p],
          *[f"{baseline['pools'][p][hours.index(h)]:.3f}" for h in (8, 15, 21)],
          f"{baseline['pools'][p][peak_i]:.3f}") for p in pools])
    network_table = html_table(["Time (h)", "Offered (MBph)", "Served (MBph)", "Unserved (MBph)"],
        [(f"{hour:.6f}", *[f"{baseline[key][i]:.6f}" for key in ("offered", "served", "unserved")])
         for i, hour in enumerate(hours)])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Traffic load baseline · K={args.k_pools}, S={args.synthetic_count}</title>
<style>body{{font:16px system-ui;color:#203047;max-width:1300px;margin:30px auto;padding:0 20px}}
h1,h2{{color:#163b65}}section{{margin:35px 0}}.chart,.scroll{{overflow-x:auto}}
.chart svg{{width:100%;height:auto;min-width:650px}}table{{border-collapse:collapse;width:100%}}
th,td{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}th{{background:#edf3f9}}
td{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:bold}}</style>
<h1>Traffic load baseline · K={args.k_pools}, S={args.synthetic_count}</h1>
<p>Existing minimum-delay assignments are fixed. No load balancing, pool relocation,
processing-card rounding or capacity limit is applied.</p>
<section><h2>Experiment assumptions</h2>{settings}
<p>Peak values are simulation inputs, not measured traffic. MBph is retained as the supplied
load-rate unit. Samples are rates: they are not multiplied by the sampling interval.
Curves are linearly connected for display and periodically closed at 24:00; statistics and CSV use only original samples.</p>
<details><summary>Input files and fingerprints</summary>{sources}</details></section>
<section><h2>Daily profiles</h2>{figures[0]}
<p>The mixed curve is normalized after blending, so xpm is its actual peak per RRH.
The same category profile and peak apply to every RRH of that category.</p></section>
<section><h2>Pool load before balancing</h2>{''.join(figures[1:4])}{pool_table}</section>
<section><h2>Overall network demand</h2>{figures[4]}
<p>The peak is selected using the actual category counts and assumed peaks, including
offered demand from any unserved RRHs. Equal maxima use the earliest sample.
Aggregate offered demand does not depend on reassignment between pools.</p>
<details><summary>Assigned-mix network time series</summary>{network_table}</details></section>
<section><h2>All-residential and all-office comparison</h2>{figures[5]}
<p>All three cases use the same delay assignments and the same time: the assigned-mix
offered-demand peak. All-residential uses rpm; all-office uses opm. These are category
counterfactuals, not new geographic scenarios.</p></section></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", "--k-pools", type=int, required=True)
    parser.add_argument("-s", "--synthetic-count", type=int, default=0)
    for arg in ("rpm", "opm", "xpm"):
        parser.add_argument(f"--{arg}", type=float, required=True, help="Assumed per-RRH peak in MBph")
    parser.add_argument("--rw", type=float, default=.5, help="Residential weight within Mixed (default: 0.5)")
    parser.add_argument("--day", choices=("mon", "tue", "wed", "thu", "fri", "sat", "sun"), default="mon")
    parser.add_argument("--traffic", type=Path, default=ROOT / "data/processed/scenario_sites_traffic_random.csv")
    parser.add_argument("--profiles", type=Path, default=ROOT / "data/input/traffic.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/traffic")
    args = parser.parse_args()
    try:
        if args.k_pools < 1 or args.synthetic_count < 0:
            raise ValueError("K must be positive and S nonnegative")
        tag = f"k{args.k_pools}" + (f"_s{args.synthetic_count}" if args.synthetic_count else "")
        summary_path = ROOT / "output/delay" / f"rrh_delay_{tag}_summary.csv"
        links_path = ROOT / "output/delay" / f"rrh_pool_{tag}_links.csv"
        inputs = [args.traffic, args.profiles, summary_path, links_path]
        missing = [str(p) for p in inputs if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))
        summaries = read_csv(summary_path, {"rrh_id", "latitude", "longitude", "is_synthetic", "service_status",
            "best_feasible_bbu_pool", "feasible_pool_count", "feasible_pools"})
        traffic = read_csv(args.traffic, {"rrh_id", "latitude", "longitude", "is_synthetic", "traffic_category"})
        rrhs = match_traffic(summaries, traffic, args.synthetic_count)
        links = read_csv(links_path, {"rrh_id", "bbu_pool", "rtt_us", "is_feasible", "is_best_feasible"})
        pools = validate_links(rrhs, links, args.k_pools)
        hours, profiles, columns = load_profiles(args.profiles, args.day, args.rw)
        peaks = dict(zip(CATEGORIES, (args.rpm, args.opm, args.xpm)))
        loads, counts = aggregate_load(rrhs, pools, profiles, peaks)
        page = build_report(hours, profiles, peaks, loads, counts, rrhs, pools, args, inputs, columns)
        csv_path = args.output_dir / f"traffic_load_{tag}.csv"
        html_path = args.output_dir / f"traffic_load_{tag}_report.html"
        if any(p.resolve() in {i.resolve() for i in inputs} for p in (csv_path, html_path)):
            raise ValueError("Outputs must not overwrite input files")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=("scenario", "time_hour", "scope", "bbu_pool", "rrh_count", "load_mbph"))
            writer.writeheader(); writer.writerows(csv_records(hours, loads, counts))
        html_path.write_text(page, encoding="utf-8")
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    peak = max(range(len(hours)), key=lambda i: loads["assigned_mix"]["offered"][i])
    print(f"RRHs: {len(rrhs)} | Pools: {len(pools)} | Peak hour: {hours[peak]:.6g}")
    print(f"Assumed peaks (MBph): rpm={args.rpm:g}, opm={args.opm:g}, xpm={args.xpm:g}; rw={args.rw:g}")
    print(f"CSV: {csv_path}\nReport: {html_path}")


if __name__ == "__main__":
    main()
