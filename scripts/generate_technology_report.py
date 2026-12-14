#!/usr/bin/env python3
"""Report saved assignments from the independent technology-capacity experiment."""
import argparse
from collections import Counter
import csv
import io
import math

if __package__:
    from . import technology_traffic as tech
    from . import generate_balancing_report as comparison
    from .analyze_traffic_load import html_table
else:
    import technology_traffic as tech
    import generate_balancing_report as comparison
    from analyze_traffic_load import html_table


def load_experiment(k, s, hour, scenario, directory, root=tech.ROOT):
    _, _, tag = tech.balance.input_paths(k, s, root)
    candidates = []
    for path in directory.glob(f"technology_{tag}_h*_parameters.csv"):
        records = tech.balance.read_csv(path, {"model", "k", "s", "analysis_hour", "requested_hour", "scenario", "unit"})
        if len(records) != 1:
            raise ValueError("Experiment parameters must have one row")
        record = records[0]
        if record["scenario"] != scenario:
            continue
        if (hour == "peak" and record["requested_hour"] == "peak") or (
                hour != "peak" and comparison.close(record["analysis_hour"], tech.balance.number(hour, "Hour"))):
            candidates.append((path, record))
    if len(candidates) != 1:
        raise ValueError("Expected one saved technology experiment for this K/S, hour and scenario; run balance_technology_assignments.py first")
    parameters_path, record = candidates[0]
    if (record["model"] != tech.MODEL or int(record["k"]) != k or int(record["s"]) != s
            or record["unit"] != "MBph"):
        raise ValueError("Unexpected technology experiment parameters")
    model_path = tech.verify_source(record, "model", tech.model_paths(directory, tag)[2])
    model = tech.load_model(k, s, model_path.parent, root)
    assigned = {"delay": {i: row["best_feasible_bbu_pool"] for i, row in model["rrhs"].items()}}
    baseline = tech.daily_load(model, assigned["delay"], scenario)
    index = tech.balance.select_time(record["requested_hour"], model["hours"], baseline["offered"])
    selected_hour = model["hours"][index]
    if not comparison.close(selected_hour, record["analysis_hour"]):
        raise ValueError("Saved hour does not reproduce the technology demand model")
    suffix = tech.experiment_suffix(selected_hour, scenario)
    stem = f"technology_{tag}_{suffix}"
    if parameters_path.name != f"{stem}_parameters.csv":
        raise ValueError("Experiment filename disagrees with the recorded hour")
    assignments_path = tech.verify_source(record, "assignments", directory/f"{stem}_assignments.csv")
    pools_path = tech.verify_source(record, "pools", directory/f"{stem}_pools.csv")
    rows = tech.balance.unique_index(tech.balance.read_csv(assignments_path, {"rrh_id"}), "rrh_id")
    if set(rows) != set(model["rrhs"]):
        raise ValueError("Saved assignments refer to a different RRH scenario")
    stages, orders = {}, {}
    for method in ("count", "load"):
        assigned[method], stages[method], orders[method] = {}, {}, {}
        for identifier, source in model["rrhs"].items():
            row = rows[identifier]
            pool = row[f"{method}_bbu_pool"]
            n = int(source["feasible_pool_count"])
            expected_stage = "unserved" if not n else "fixed" if n == 1 else method
            if (row[f"{method}_stage"] != expected_stage or (not n and pool)
                    or (n and (pool not in model["pools"] or not tech.balance.flag(model["links"][identifier, pool]["is_feasible"])))
                    or (n == 1 and pool != assigned["delay"][identifier])):
                raise ValueError(f"Infeasible or inconsistent {method} assignment for {identifier}")
            assigned[method][identifier] = pool
            stages[method][identifier] = expected_stage
            orders[method][identifier] = int(row[f"{method}_order"]) if n else ""
        sequence = [v for v in orders[method].values() if v != ""]
        if sorted(sequence) != list(range(1, len(sequence)+1)):
            raise ValueError("Assignment orders are not contiguous and unique")
        fixed = [orders[method][i] for i in rows if stages[method][i] == "fixed"]
        flexible = [orders[method][i] for i in rows if stages[method][i] == method]
        if fixed and flexible and max(fixed) >= min(flexible):
            raise ValueError("Mandatory RRHs were not assigned first")
    loads = tech.demand_at(model, index, scenario)
    run = dict(assignments=assigned, stages=stages, orders=orders, loads=loads, scenario=scenario)
    # Reconstruct tables from saved decisions, without rerunning a balancer.
    for expected in tech.assignment_rows(model, run):
        actual = rows[expected["rrh_id"]]
        for field, value in expected.items():
            if field not in actual:
                raise ValueError(f"Missing assignment column: {field}")
            if isinstance(value, bool):
                valid = tech.balance.flag(actual[field]) == value
            elif isinstance(value, (float, int)) or field.endswith(("_mbph", "_distance_km", "_rtt_us")) and value != "":
                valid = comparison.close(actual[field], value)
            else:
                valid = str(actual[field]) == str(value)
            if not valid:
                raise ValueError(f"Inconsistent {field} for {expected['rrh_id']}")
    comparison.validate_summary(pools_path, tech.pool_rows(model, run))
    unmet = math.fsum(loads[i] for i, row in model["rrhs"].items() if row["service_status"] == "unserved")
    if not comparison.close(math.fsum(loads.values()), record["offered_load_mbph"]) or not comparison.close(unmet, record["unserved_load_mbph"]):
        raise ValueError("Recorded total demand differs from the reconstructed model")
    daily = {m: tech.daily_load(model, a, scenario) for m, a in assigned.items()}
    for method in daily:
        for scope in ("offered", "served", "unserved"):
            if not all(comparison.close(a, b) for a, b in zip(daily["delay"][scope], daily[method][scope])):
                raise ValueError("Network traffic is not conserved")
    return dict(rrhs=model["rrhs"], pools=model["pools"], links=model["links"], assignments=assigned,
        loads=loads, daily=daily, hours=model["hours"], hour=selected_hour, scenario=scenario, tag=tag, suffix=suffix,
        model_data=model, record=record, sources=dict(**model["paths"], assignments=assignments_path, pools=pools_path,
                                                     parameters=parameters_path))


def report_html(experiment):
    metrics, counts, loads = comparison.method_metrics(experiment)
    charts = comparison.plot_charts(experiment, metrics, counts, loads, 1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    extra = []
    def save(fig):
        buffer = io.StringIO(); fig.savefig(buffer, format="svg", bbox_inches="tight"); plt.close(fig)
        extra.append("<div class='chart'><svg"+buffer.getvalue().split("<svg", 1)[1]+"</div>")
    model = experiment["model_data"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for c, color in zip(tech.CATEGORIES, comparison.COLORS):
        ax.plot(model["hours"]+[24], model["profiles"][c]+[model["profiles"][c][0]], label=c, color=color)
    ax.set(title="Mean weekday profiles · no renormalization", xlabel="Time (h)", ylabel="Activity factor", xlim=(0, 24), ylim=(0, 1.03))
    ax.grid(alpha=.2); ax.legend(); save(fig)
    for hour in (8, 15, 21):
        i = model["hours"].index(hour)
        fig, ax = plt.subplots(figsize=(max(10, len(model["pools"])*.4), 4))
        ax.bar(model["pools"], [experiment["daily"]["delay"]["pools"][p][i] for p in model["pools"]], color=comparison.COLORS[0])
        ax.set(title=f"Delay-only pool load · mean weekday at {hour:02d}:00", ylabel="Load (MBph)")
        ax.tick_params(axis="x", labelrotation=60); ax.grid(axis="y", alpha=.2); save(fig)
    counterfactuals = {scenario: tech.daily_load(model, experiment["assignments"]["delay"], scenario)
                      for scenario in tech.SCENARIOS}
    fig, ax = plt.subplots(figsize=(11, 4))
    for (scenario, label), color in zip(tech.SCENARIOS.items(), comparison.COLORS):
        values = counterfactuals[scenario]["offered"]
        ax.plot(model["hours"]+[24], values+[values[0]], label=label, color=color)
    ax.axvline(experiment["hour"], color="#777", linestyle=":", label="Design hour")
    ax.set(title="Overall offered network load · mean weekday", xlabel="Time (h)", ylabel="Load (MBph)", xlim=(0, 24))
    ax.grid(alpha=.2); ax.legend(); save(fig)
    index = tech.balance.select_time(str(experiment["hour"]), model["hours"], counterfactuals["assigned_mix"]["offered"])
    fig, ax = plt.subplots(figsize=(max(11, len(model["pools"])*.4), 4))
    for j, ((scenario, label), color) in enumerate(zip(tech.SCENARIOS.items(), comparison.COLORS)):
        ax.bar([i+(j-1)*.25 for i in range(len(model["pools"]))],
               [counterfactuals[scenario]["pools"][p][index] for p in model["pools"]], width=.25, label=label, color=color)
    ax.set_xticks(range(len(model["pools"])), model["pools"], rotation=60, ha="right")
    ax.set_title("Traffic-composition sensitivity · fixed delay assignments at the design hour", pad=50)
    ax.set(ylabel="Load (MBph)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3); save(fig)
    parameters = model["record"]
    technology_counts = Counter(r["capacity_technology"] for r in model["rrhs"].values())
    settings = html_table(["Parameter", "Value"], [
        ("Model", tech.MODEL), ("K / S", f"{parameters['k']} / {parameters['s']}"),
        ("Scenario", experiment["scenario"]), ("Analysis hour", f"{experiment['hour']:.10g}"),
        ("Hour selection", experiment["record"]["requested_hour"]),
        ("Weekdays", "Monday-Friday; arithmetic mean of daily normalized input profiles"),
        ("Mixed", tech.MIX_RULE), ("Residential weight (rw)", parameters["rw"]),
        ("Utilization multipliers ru / ou / xu", f"{parameters['ru']} / {parameters['ou']} / {parameters['xu']}"),
        ("Synthetic capacity rule", parameters["synthetic_capacity_rule"]),
        ("Formula source", parameters["formula_source"])])
    rates, overhead = tech.capacities()
    capacities = html_table(["Capacity technology", "RRHs", "Theoretical Mbps", "Theoretical MB/h"],
        [(t, technology_counts[t], f"{rates[t]:.9f}", f"{rates[t]*450:.6f}") for t in ("4G", "5G")])
    metric_keys = [("served", "Served RRHs"), ("unserved", "Unserved RRHs"), ("changed", "Changed vs delay"),
        ("count_mean", "Mean RRHs per pool"), ("count_max", "Max RRHs per pool"), ("count_cv", "RRH count CV"),
        ("load_mean", "Mean load per pool (MBph)"), ("load_max", "Max pool load (MBph)"),
        ("load_std", "Pool load std (MBph)"), ("load_cv", "Pool load CV"),
        ("distance_mean", "Mean distance (km)"), ("distance_max", "Max distance (km)"),
        ("rtt_mean", "Mean RTT (µs)"), ("rtt_max", "Max RTT (µs)")]
    summary = html_table(["Metric", *comparison.METHODS.values()],
        [(label, *[comparison.display(metrics[m][key]) for m in comparison.METHODS]) for key, label in metric_keys])
    pools_table = html_table(["Pool", *[f"{v} · RRHs" for v in comparison.METHODS.values()],
                            *[f"{v} · MBph" for v in comparison.METHODS.values()]],
        [(p, *[counts[m][p] for m in comparison.METHODS], *[comparison.display(loads[m][p]) for m in comparison.METHODS])
         for p in model["pools"]])
    details = html_table(["RRH", "Source ID", "Category", "Capacity tech", "Load (MBph)", *comparison.METHODS.values()],
        [(i, r["traffic_rrh_id"], tech.category(r, experiment["scenario"]), r["capacity_technology"],
          comparison.display(experiment["loads"][i]), *[experiment["assignments"][m][i] or "Unserved" for m in comparison.METHODS])
         for i, r in sorted(model["rrhs"].items())])
    fingerprints = html_table(["Input", "SHA-256"], [(str(p.resolve()), tech.fingerprint(p)) for p in experiment["sources"].values()])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Technology-capacity experiment · {experiment['tag']}</title><style>
body{{font:16px system-ui;color:#203047;max-width:1300px;margin:30px auto;padding:0 20px}}
h1,h2{{color:#163b65}}section{{margin:35px 0}}.scroll,.chart{{overflow-x:auto}}
.chart svg{{width:100%;height:auto;min-width:650px}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}th{{background:#edf3f9}}
td{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:bold}}</style>
<h1>Technology-capacity experiment · {experiment['tag']}</h1>
<p>Independent of the category-peak experiment. Load = theoretical technology capacity × category
utilization × mean weekday activity. No observed traffic peaks or processing-card capacities are inferred.</p>
<section><h2>Model and inputs</h2>{settings}{capacities}
<p>LTE: 100 RB, spectral efficiency 5.5547, 2 MIMO layers and overhead {overhead:.8%}.
NR: 273 PRB, numerology 1, Qm=8, code rate 948/1024, DL fraction 0.75, overhead 14%, 4 layers.
Mbps × 450 = decimal MB/h. Synthetic RRHs use LTE capacity regardless of their previous technology label.</p>
<p>Utilizations are simulation assumptions, not measurements. The weekday profiles are averages of
normalized daily curves, not averages of measured absolute demand. None is renormalized; in particular,
Mixed need not reach activity 1. With utilization 1, capacity is an upper reference, not a forced daily peak.</p>
<details><summary>Input fingerprints</summary>{fingerprints}</details></section>
<section><h2>Mean weekday profiles</h2>{extra[0]}</section>
<section><h2>Baseline at 08:00, 15:00 and 21:00</h2>{''.join(extra[1:4])}</section>
<section><h2>Overall offered network load</h2>{extra[4]}
<p>These are different traffic-composition scenarios on the same RRHs. Each RRH retains its technology
capacity. For any one scenario, total offered demand is independent of reassignment between pools.</p></section>
<section><h2>Traffic-composition sensitivity before balancing</h2>{extra[5]}
<p>All three cases use the same delay assignments and the same design hour. Only effective traffic categories
and their utilization multipliers change; this is not a new geographic scenario or a reoptimized assignment.</p></section>
<section><h2>Three-method comparison at the design hour</h2>{summary}{charts['counts']}{charts['loads']}{pools_table}
<p>Both balancing methods retain the original pools and delay-feasible links. Singleton choices remain fixed;
RRHs without feasible links remain unserved. Load balancing is a greedy heuristic. Count and load statistics
include empty pools; distance/RTT statistics include served RRHs only.</p></section>
<section><h2>Distance distribution</h2>{charts['distances']}
<p>Intervals include their left endpoint and exclude the right one, except the final interval, which includes both.</p></section>
<section><h2>Mean processing requirement</h2>{charts['mean']}
<p>The mean is equal because served traffic and K are conserved. Compare maximum load, standard deviation
and CV to assess distribution. Radio throughput is used as the MBph load proxy; no MBph-to-GOPS conversion,
installed pool capacity limit or processing-card count is assumed.</p></section>
<section><h2>Static assignments throughout the weekday</h2>{charts['daily']}
<p>The design hour maximizes total offered demand when requested as peak. These are static assignments evaluated
over the day, not connections switched hourly. Reoptimizing at other hours requires separate executions.</p></section>
<section><h2>RRH details</h2><details><summary>All {len(model['rrhs'])} RRHs</summary>{details}</details></section></html>''', metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", "--k-pools", type=int, required=True)
    parser.add_argument("-s", "--synthetic-count", type=int, default=0)
    parser.add_argument("--hour", default="peak")
    parser.add_argument("--scenario", choices=tuple(tech.SCENARIOS), default="assigned_mix")
    parser.add_argument("--input-dir", type=tech.Path, default=tech.OUTPUT)
    parser.add_argument("--output-dir", type=tech.Path, default=tech.OUTPUT)
    args = parser.parse_args()
    try:
        experiment = load_experiment(args.k_pools, args.synthetic_count, args.hour, args.scenario, args.input_dir)
        page, metrics = report_html(experiment)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir/f"technology_{experiment['tag']}_{experiment['suffix']}_report.html"
        output.write_text(page, encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    print(f"Report: {output}")
    print(f"Capacity technologies: {dict(Counter(r['capacity_technology'] for r in experiment['rrhs'].values()))}")
    for method, m in metrics.items():
        print(f"{method}: served={m['served']}, changed={m['changed']}, load CV={m['load_cv']:.6f}")


if __name__ == "__main__":
    main()
