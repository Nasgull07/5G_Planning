#!/usr/bin/env python3
"""Unbounded territorial K-Median reference and nearest-pool distance CDFs.

Keep the original KML classification and RRH-proportional pool quotas. Optimize
total distance only: no radius, RTT limit, coverage repair, balancing or weights.
Assign each RRH to its nearest pool across the entire network, then group CDFs
by RRH origin territory. Percentiles are empirical inverse-CDF quantiles.
"""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer

if __package__:
    from . import bbu_initial_assignment_kmedian as zoned
else:
    import bbu_initial_assignment_kmedian as zoned


def select_unbounded_medoids(X, zone_ids, quotas, max_iter=500):
    """Quota-preserving greedy BUILD and first-improvement PAM, without radius."""
    X, zone_ids = np.asarray(X, dtype=float), np.asarray(zone_ids)
    if X.ndim!=2 or not len(X) or not np.isfinite(X).all():
        raise ValueError("Expected nonempty finite coordinates")
    if zone_ids.shape!=(len(X),) or not np.isin(zone_ids, [0, 1]).all():
        raise ValueError("Every RRH must belong to one of the two territories")
    if (len(quotas)!=2 or any(not isinstance(q, (int, np.integer)) or q<0 for q in quotas)
            or not 1<=sum(quotas)<=len(X) or max_iter<0):
        raise ValueError("Invalid territorial quotas or iteration limit")
    zone_ids = zone_ids.astype(int)
    if any(quotas[z]>int((zone_ids==z).sum()) for z in range(2)):
        raise ValueError("A pool quota exceeds the number of candidate RRH sites in its territory")
    D = np.linalg.norm(X[:, None, :]-X[None, :, :], axis=2)
    nearest = np.full(len(X), np.inf)
    selected, used = [], [0, 0]
    for _ in range(sum(quotas)):
        candidates = [i for i in range(len(X)) if i not in selected and used[zone_ids[i]]<quotas[zone_ids[i]]]
        costs = np.minimum(nearest[:, None], D[:, candidates]).sum(axis=0)
        chosen = candidates[int(np.argmin(costs))]
        selected.append(chosen)
        used[zone_ids[chosen]] += 1
        nearest = np.minimum(nearest, D[:, chosen])
    build_cost = float(nearest.sum())
    accepted, converged = 0, False
    for _ in range(max_iter):
        dist = D[:, selected]
        best_slot = np.argmin(dist, axis=1)
        best = dist[np.arange(len(X)), best_slot]
        second = np.partition(dist, 1, axis=1)[:, 1] if len(selected)>1 else np.full(len(X), np.inf)
        current_cost = float(best.sum())
        improved = False
        selected_set = set(selected)
        for slot, index in enumerate(selected):
            excluding = np.where(best_slot==slot, second, best)
            for candidate in np.flatnonzero(zone_ids==zone_ids[index]):
                if int(candidate) in selected_set:
                    continue
                trial_cost = float(np.minimum(excluding, D[:, candidate]).sum())
                if trial_cost<current_cost-1e-6:
                    selected[slot] = int(candidate)
                    accepted += 1
                    improved = True
                    break
            if improved:
                break
        if not improved:
            converged = True
            break
    final_cost = float(D[:, selected].min(axis=1).sum())
    if final_cost>build_cost+1e-6 or np.bincount(zone_ids[selected], minlength=2).tolist()!=list(quotas):
        raise RuntimeError("Distance optimization violated quotas or increased its objective")
    return selected, dict(build_total_distance_km=build_cost/1000, total_distance_km=final_cost/1000,
                          accepted_swaps=accepted, local_search_converged=converged)


def nearest_assignments(rrhs, X, selected, zone_ids, territories, k):
    selected = sorted(selected, key=lambda i: (int(zone_ids[i]), str(rrhs.iloc[i].rrh_id)))
    pool_ids = [f"BBU_{i+1:02d}" for i in range(len(selected))]
    distances = np.linalg.norm(X[:, None, :]-X[selected][None, :, :], axis=2)/1000
    slots = [min(range(len(selected)), key=lambda j: (distances[i, j], pool_ids[j])) for i in range(len(X))]
    pools = rrhs.iloc[selected].copy().reset_index(drop=True)
    pools["k"], pools["bbu_pool"] = k, pool_ids
    pools["territory_id"] = zone_ids[selected]
    pools["territory_name"] = [territories[z]["name"] for z in zone_ids[selected]]
    pools["num_assigned_rrhs"] = np.bincount(slots, minlength=len(selected))
    rows = rrhs.copy()
    rows["k"] = k
    rows["territory_id"] = zone_ids
    rows["territory_name"] = [territories[z]["name"] for z in zone_ids]
    rows["bbu_pool"] = [pool_ids[j] for j in slots]
    rows["bbu_site_id"] = [str(pools.iloc[j].site_id) for j in slots]
    rows["bbu_territory_id"] = [int(zone_ids[selected[j]]) for j in slots]
    rows["bbu_territory_name"] = [territories[zone_ids[selected[j]]]["name"] for j in slots]
    rows["nearest_distance_km"] = distances[np.arange(len(X)), slots]
    rows["propagation_rtt_us"] = rows.nearest_distance_km*zoned.RTT_US_PER_KM
    rows["cross_territory_link"] = rows.territory_id!=rows.bbu_territory_id
    return rows, pools


def distance_statistics(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError("Distance samples must be nonempty, finite and nonnegative")
    quantiles = np.quantile(values, [.5, .9, .95, .99], method="inverted_cdf")
    return dict(mean_distance_km=float(values.mean()), p50_distance_km=float(quantiles[0]),
                p90_distance_km=float(quantiles[1]), p95_distance_km=float(quantiles[2]),
                p99_distance_km=float(quantiles[3]), max_distance_km=float(values.max()))


def _label(territory, index):
    name = territory["name"].casefold()
    return "Metropolitan area" if "barcelona" in name else "Rest of study area" if "resto" in name else f"Area {index+1}"


def _cdf(axis, values, label, color):
    values = np.sort(np.asarray(values))
    axis.step(np.r_[0., values], np.r_[0., np.arange(1, len(values)+1)/len(values)],
              where="post", label=label, color=color, linewidth=2)


def plot_case(rows, territories, k):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True, constrained_layout=True)
    maximum = max(float(rows.nearest_distance_km.max())*1.05, .1)
    for z, axis in enumerate(axes):
        values = rows.loc[rows.territory_id==z, "nearest_distance_km"].to_numpy()
        axis.set(title=f"Area {z+1}: {_label(territories[z], z)}", xlabel="Nearest-pool distance [km]",
                 ylabel="Cumulative probability", xlim=(0, maximum), ylim=(0, 1.03))
        if len(values):
            stats = distance_statistics(values)
            _cdf(axis, values, f"RRHs: {len(values)}", "#0072b2" if z==0 else "#009e73")
            for field, label, color, style in (("p90_distance_km", "P90", "#aa8800", ":"),
                    ("p95_distance_km", "P95", "#d55e00", "--"), ("p99_distance_km", "P99", "#b3261e", "-.")):
                axis.axvline(stats[field], linestyle=style, color=color, linewidth=1.2,
                             label=f"{label}: {stats[field]:.3f} km")
            axis.scatter([stats["max_distance_km"]], [1.], marker="s", color="#222222", s=28,
                         zorder=5, label=f"Max/P100: {stats['max_distance_km']:.3f} km")
            axis.legend(loc="lower right", fontsize=9)
        else:
            axis.text(.5, .5, "No RRHs in this territory", transform=axis.transAxes, ha="center")
        axis.grid(alpha=.25)
    fig.suptitle(f"Empirical CDF of nearest-pool distance — K={k}\nUnbounded territorial K-Median; before balancing", fontsize=13)
    return fig


def plot_comparison(rows, territories, ks):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True, constrained_layout=True)
    maximum = max(float(rows.nearest_distance_km.max())*1.05, .1)
    colors = plt.get_cmap("tab10")
    for z, axis in enumerate(axes):
        for i, k in enumerate(ks):
            values = rows.loc[(rows.k==k)&(rows.territory_id==z), "nearest_distance_km"]
            if len(values):
                _cdf(axis, values, f"K={k}", colors(i%10))
        axis.set(title=f"Area {z+1}: {_label(territories[z], z)}", xlabel="Nearest-pool distance [km]",
                 ylabel="Cumulative probability", xlim=(0, maximum), ylim=(0, 1.03))
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend(loc="lower right")
    fig.suptitle("Nearest-pool distance by territory and deployment size", fontsize=13)
    return fig


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_experiment(ks=(30, 35, 40), input_path=None, kml_path=None, output_dir=None, max_iter=500):
    root = zoned.find_project_root(Path(__file__))
    input_path = Path(input_path) if input_path is not None else root/"data/processed/scenario_sites.csv"
    kml_path = Path(kml_path) if kml_path is not None else root/"data/input/separated_area.kml"
    directory = Path(output_dir) if output_dir is not None else Path(__file__).parent/"output/distance_cdf_reference"
    if not ks or len(set(ks))!=len(ks) or any(k<1 for k in ks) or max_iter<0:
        raise ValueError("Select distinct positive K values and a nonnegative iteration limit")
    ks = sorted(ks)
    hashes = [fingerprint(p) for p in (input_path, kml_path)]
    rrhs = zoned.load_rrhs(str(input_path))
    tr = Transformer.from_crs("EPSG:4326", "EPSG:25831", always_xy=True)
    X = np.column_stack(tr.transform(rrhs.longitude.to_numpy(), rrhs.latitude.to_numpy(), errcheck=True))
    territories = zoned.load_territories_from_kml(kml_path, tr)
    zones, snapped = zoned.classify_rrhs_by_territories(X, territories)
    assignments, pool_tables, statistics, parameter_rows = [], [], [], []
    for k in ks:
        quotas = zoned.compute_proportional_quotas(zones, k)
        selected, diagnostics = select_unbounded_medoids(X, zones, quotas, max_iter)
        rows, pools = nearest_assignments(rrhs, X, selected, zones, territories, k)
        if len(rows)!=len(rrhs) or int(pools.num_assigned_rrhs.sum())!=len(rrhs):
            raise RuntimeError("Nearest assignments did not preserve all RRHs")
        assignments.append(rows); pool_tables.append(pools)
        for z, territory in enumerate(territories):
            group = rows.loc[rows.territory_id==z]
            if not len(group):
                continue
            stats = distance_statistics(group.nearest_distance_km)
            record = dict(k=k, territory_id=z, territory_name=territory["name"], area_km2=territory["area_km2"],
                          rrh_count=len(group), bbu_pool_quota=quotas[z], cross_territory_rrhs=int(group.cross_territory_link.sum()), **stats)
            for field in ("p90", "p95", "p99", "max"):
                record[f"{field}_propagation_rtt_us"] = stats[f"{field}_distance_km"]*zoned.RTT_US_PER_KM
            statistics.append(record)
        parameter_rows.append(dict(
            k=k, synthetic_count=int(rrhs.is_synthetic.sum()), rrh_count=len(rrhs),
            area1_rrhs=int((zones==0).sum()), area2_rrhs=int((zones==1).sum()),
            area1_pools=quotas[0], area2_pools=quotas[1], boundary_snapped_rrhs=snapped,
            objective="minimum total nearest-pool distance with fixed territorial pool quotas",
            radius_constraint="none", coverage_repair="none", balancing="none", cross_territory_links=True,
            quantile_method="empirical inverse CDF (inverted_cdf)", rtt_us_per_km=zoned.RTT_US_PER_KM,
            max_iter=max_iter, **diagnostics,
            scenario_input=str(input_path.resolve()), scenario_sha256=hashes[0],
            kml_input=str(kml_path.resolve()), kml_sha256=hashes[1],
            script_sha256=fingerprint(__file__), territorial_helper_sha256=fingerprint(zoned.__file__),
        ))
        print(f"K={k} | quotas={quotas} | mean distance={rows.nearest_distance_km.mean():.3f} km | "
              f"max={rows.nearest_distance_km.max():.3f} km | swaps={diagnostics['accepted_swaps']} | "
              f"converged={diagnostics['local_search_converged']}", flush=True)
    if hashes != [fingerprint(p) for p in (input_path, kml_path)]:
        raise RuntimeError("Input files changed during the experiment")
    all_rows, all_pools = pd.concat(assignments, ignore_index=True), pd.concat(pool_tables, ignore_index=True)
    stats, parameters = pd.DataFrame(statistics), pd.DataFrame(parameter_rows)
    s = int(rrhs.is_synthetic.sum())
    tag = "k"+'-'.join(map(str, ks))+(f"_s{s}" if s else "")
    prefix = f"territory_distance_{tag}"
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for frame, name in ((all_rows, "rrhs"), (all_pools, "pools"), (stats, "percentiles"), (parameters, "parameters")):
        path = directory/f"{prefix}_{name}.csv"
        frame.to_csv(path, index=False)
        outputs.append(path)
    def figure(fig, name, caption):
        path = directory/name
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
        outputs.append(path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption, quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>'
    plots = figure(plot_comparison(all_rows, territories, ks), f"{prefix}_comparison.png",
                   "Both territories use the same distance scale. RRHs are grouped by origin; their nearest pool may be across the boundary.")
    for k, rows in zip(ks, assignments):
        image_tag = f"k{k}"+(f"_s{s}" if s else "")
        plots += figure(plot_case(rows, territories, k), f"territory_distance_{image_tag}_cdf.png",
                        f"K={k}: empirical P90, P95, P99 and maximum distance in each territory; identical horizontal scales.")
    def table(frame):
        return '<div class="table">'+frame.to_html(index=False, border=0, float_format=lambda x:f"{x:.3f}", na_rep="—")+'</div>'
    territory_table = pd.DataFrame([dict(area=z+1, name=t["name"], area_km2=t["area_km2"], rrhs=int((zones==z).sum()))
                                    for z,t in enumerate(territories)])
    display = stats[["k", "territory_name", "rrh_count", "bbu_pool_quota", "mean_distance_km", "p90_distance_km", "p95_distance_km", "p99_distance_km", "max_distance_km"]].copy()
    display.columns = ["K", "RRH origin territory", "RRHs", "Pool quota", "Mean [km]", "P90 [km]", "P95 [km]", "P99 [km]", "Maximum [km]"]
    rtt = stats[["k", "territory_name", "p90_propagation_rtt_us", "p95_propagation_rtt_us", "p99_propagation_rtt_us", "max_propagation_rtt_us"]].copy()
    rtt.columns = ["K", "RRH origin territory", "P90 RTT [µs]", "P95 RTT [µs]", "P99 RTT [µs]", "Maximum RTT [µs]"]
    links = ''.join(f'<li><a href="{escape(p.name, quote=True)}">{escape(p.name)}</a></li>' for p in outputs)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Territorial distance CDF reference</title><style>body{{font:16px/1.6 system-ui;background:#f1f5f9;color:#182b42;margin:0}}main{{max-width:1400px;margin:auto;padding:24px}}section,header{{background:white;padding:24px;margin-bottom:24px;border-radius:12px}}header{{background:#123b61;color:white}}img{{width:100%;height:auto}}figure{{margin:24px 0}}figcaption{{text-align:center;color:#526277}}.table{{overflow:auto}}table{{border-collapse:collapse;font-size:14px}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}th{{background:#eaf1f8}}code{{overflow-wrap:anywhere}}</style></head><body><main>
<header><h1>Territorial nearest-pool distance CDF</h1><p>Unbounded reference before balancing — K={', '.join(map(str,ks))}</p></header>
<section><h2>Method and territories</h2><p>The same scenario and KML classification are used as the territorial placement prototype.
Pool quotas remain proportional to RRH counts. Locations minimize the sum of distances using greedy BUILD and quota-preserving PAM swaps.
No maximum distance or RTT, coverage repair, balancing or load weights are applied. No RRHs are discarded, including remote sites.</p>
<p>Each RRH connects to its nearest pool anywhere in the network. CDF groups follow the RRH’s origin territory, not the pool’s territory.
Area numbering follows increasing polygon size; it may differ from the zone numbers written in the KML names.</p>{table(territory_table)}
<p>RRHs assigned to the nearest polygon boundary: {snapped}. Placement is heuristic, with no global-optimum guarantee.
The parameter CSV records whether the permitted single-swap search converged or reached its iteration limit.</p></section>
<section><h2>Distance distributions and empirical percentiles</h2>{plots}{table(display)}</section>
<section><h2>Equivalent propagation RTT</h2><p>Conversion uses {zoned.RTT_US_PER_KM:g} µs/km, the prototype’s propagation-only model. These values are observations, not imposed delay limits.</p>{table(rtt)}</section>
<section><h2>How to use these distances</h2><p>A P95 radius gives at least 95% nearest-pool coverage in that territory with these fixed reference sites, not necessarily full coverage.
For 100% coverage at these sites, each territory’s radius must reach its observed maximum. Smaller thresholds leave some RRHs without a feasible connection.</p>
<p>These percentiles are candidates for later coverage and balancing experiments, not automatically optimal engineering thresholds.
Balancing may require additional feasible alternatives and higher RTT. Moving the pool locations changes the reference CDF and its required radii.</p></section>
<section><h2>Data and reproducibility</h2><p>Generated {now}. All figures are embedded for offline viewing; standalone 300-dpi PNGs and consolidated CSVs are also saved.
Input and code fingerprints, quotas and iteration diagnostics are in the parameter CSV. No changes were made to the territorial placement prototype or its earlier results.</p><ul>{links}</ul></section>
</main></body></html>"""
    path = directory/f"{prefix}_report.html"
    path.write_text(report, encoding="utf-8")
    outputs.append(path)
    return stats, parameters, outputs


def main():
    root = zoned.find_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", nargs="+", type=int, default=[30,35,40])
    parser.add_argument("--input", "--input_path", dest="input_path", type=Path, default=root/"data/processed/scenario_sites.csv")
    parser.add_argument("--kml", "--kml_path", dest="kml_path", type=Path, default=root/"data/input/separated_area.kml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum PAM swaps per K (default: 500)")
    args = parser.parse_args()
    try:
        stats, _, outputs = run_experiment(args.k, args.input_path, args.kml_path, args.output_dir, args.max_iter)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(stats[["k","territory_name","p90_distance_km","p95_distance_km","p99_distance_km","max_distance_km"]].to_string(index=False))
    print("HTML report:", outputs[-1])


if __name__ == "__main__":
    main()
