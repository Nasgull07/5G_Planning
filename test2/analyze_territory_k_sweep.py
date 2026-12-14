#!/usr/bin/env python3
"""Compare unbounded territorial nearest-pool CDFs across a range of K values.

Reuses the reference selector, KML classification and proportional pool quotas.
No distance/RTT limits, coverage repair, balancing or traffic weights. Results
are consolidated: no separate report or figure for every K. The offline HTML
can toggle K curves and includes percentile and marginal-distance comparisons.
"""

import argparse
import base64
from datetime import datetime, timezone
from html import escape
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
from pyproj import Transformer

if __package__:
    from . import analyze_territory_distance_cdf as reference
else:
    import analyze_territory_distance_cdf as reference


def k_range(k_min, k_max, step):
    if k_min<1 or k_max<k_min or step<1:
        raise ValueError("Require 1 <= k-min <= k-max and step >= 1")
    return list(range(k_min, k_max+1, step))


def plot_cdf_overlay(rows, territories, ks):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True, constrained_layout=True)
    norm = Normalize(min(ks), max(ks)) if len(ks)>1 else Normalize(ks[0]-.5, ks[0]+.5)
    colors = plt.get_cmap("viridis")
    maximum = max(.1, float(rows.nearest_distance_km.max())*1.04)
    for z, axis in enumerate(axes):
        for k in ks:
            values = np.sort(rows.loc[(rows.k==k)&(rows.territory_id==z), "nearest_distance_km"].to_numpy())
            if not len(values):
                continue
            line, = axis.step(np.r_[0., values], np.r_[0., np.arange(1,len(values)+1)/len(values)],
                              where="post", color=colors(norm(k)), linewidth=1.5, alpha=.9)
            line.set_gid(f"cdf-k{k}-area{z}")
        axis.set(title=f"Area {z+1}: {reference._label(territories[z], z)}", xlabel="Nearest-pool distance [km]",
                 ylabel="Cumulative probability", xlim=(0,maximum), ylim=(0,1.025))
        axis.grid(alpha=.25)
    bar = fig.colorbar(ScalarMappable(norm=norm,cmap=colors), ax=axes, label="Total BBU pools (K)", pad=.02)
    ticks = sorted(set(ks[::max(1,int(np.ceil(len(ks)/6)))]+[ks[-1]]))
    bar.set_ticks(ticks)
    bar.ax.yaxis.set_minor_locator(FixedLocator(ks))
    fig.suptitle(f"Territorial distance CDFs — K={ks[0]} to {ks[-1]}\nUnbounded nearest-pool reference, before balancing", fontsize=13)
    return fig


def plot_percentiles(summary, territories, ks):
    fig, axes = plt.subplots(1, 2, figsize=(14,5.5), sharex=True, constrained_layout=True)
    series = [("mean_distance_km","Mean","#0072b2","-"), ("p90_distance_km","P90","#009e73",":"),
              ("p95_distance_km","P95","#d55e00","--"), ("p99_distance_km","P99","#cc79a7","-."),
              ("max_distance_km","Maximum / P100","#222222","-")]
    for z, axis in enumerate(axes):
        group = summary.loc[summary.territory_id==z].sort_values("k")
        for field,label,color,style in series:
            axis.plot(group.k,group[field],label=label,color=color,linestyle=style,marker=".",linewidth=1.5)
        axis.set(title=f"Area {z+1}: {reference._label(territories[z], z)}",xlabel="Total BBU pools (K)",ylabel="Distance [km]")
        axis.set_xticks(ks)
        axis.tick_params(axis="x",labelsize=8)
        axis.grid(alpha=.25)
        if len(group):
            axis.legend(fontsize=8)
    fig.suptitle("Territorial distance summaries versus K",fontsize=13)
    return fig


def plot_marginal(runs):
    fig, axes = plt.subplots(1,2,figsize=(14,4.8),constrained_layout=True)
    axes[0].plot(runs.k,runs.global_mean_distance_km,marker="o",color="#0072b2",linewidth=1.8)
    axes[0].set(title="Network-wide mean nearest-pool distance",xlabel="Total BBU pools (K)",ylabel="Mean distance [km]")
    gains = runs.dropna(subset=["mean_distance_reduction_per_added_pool_km"])
    axes[1].bar(gains.k,gains.mean_distance_reduction_per_added_pool_km,
                color=np.where(gains.mean_distance_reduction_per_added_pool_km>=0,"#009e73","#b3261e"))
    axes[1].axhline(0,color="#333333",linewidth=1)
    axes[1].set(title="Observed marginal distance improvement",xlabel="K after adding pools",
                ylabel="Reduction in mean distance [km / added pool]")
    for axis in axes:
        axis.set_xticks(runs.k)
        axis.tick_params(axis="x",labelsize=8)
        axis.grid(alpha=.25)
    return fig


def run_sweep(k_min=20,k_max=40,step=1,input_path=None,kml_path=None,output_dir=None,max_iter=500):
    ks = k_range(k_min,k_max,step)
    if max_iter<0:
        raise ValueError("max-iter must be nonnegative")
    root = reference.zoned.find_project_root(Path(__file__))
    input_path = Path(input_path) if input_path is not None else root/"data/processed/scenario_sites.csv"
    kml_path = Path(kml_path) if kml_path is not None else root/"data/input/separated_area.kml"
    sources = [input_path,kml_path,Path(__file__),Path(reference.__file__),Path(reference.zoned.__file__)]
    hashes = {p:reference.fingerprint(p) for p in sources}
    rrhs = reference.zoned.load_rrhs(str(input_path))
    if ks[-1]>len(rrhs):
        raise ValueError(f"K must not exceed the {len(rrhs)} candidate RRH sites")
    transformer = Transformer.from_crs("EPSG:4326","EPSG:25831",always_xy=True)
    X = np.column_stack(transformer.transform(rrhs.longitude.to_numpy(),rrhs.latitude.to_numpy(),errcheck=True))
    territories = reference.zoned.load_territories_from_kml(kml_path,transformer)
    zones,snapped = reference.zoned.classify_rrhs_by_territories(X,territories)
    rows_all,pools_all,stats_rows,run_rows = [],[],[],[]
    previous = None
    for k in ks:
        quotas = reference.zoned.compute_proportional_quotas(zones,k)
        selected,diagnostics = reference.select_unbounded_medoids(X,zones,quotas,max_iter)
        rows,pools = reference.nearest_assignments(rrhs,X,selected,zones,territories,k)
        if len(rows)!=len(rrhs) or len(pools)!=k or int(pools.num_assigned_rrhs.sum())!=len(rrhs):
            raise RuntimeError(f"K={k}: placement did not preserve the complete scenario")
        rows_all.append(rows);pools_all.append(pools)
        for z,territory in enumerate(territories):
            group = rows.loc[rows.territory_id==z]
            if not len(group):
                continue
            stats = reference.distance_statistics(group.nearest_distance_km)
            record = dict(k=k,territory_id=z,territory_name=territory["name"],rrh_count=len(group),
                          bbu_pool_quota=quotas[z],cross_territory_rrhs=int(group.cross_territory_link.sum()),**stats)
            for field in ("p90","p95","p99","max"):
                record[f"{field}_propagation_rtt_us"] = stats[f"{field}_distance_km"]*reference.zoned.RTT_US_PER_KM
            stats_rows.append(record)
        global_stats = reference.distance_statistics(rows.nearest_distance_km)
        mean = global_stats["mean_distance_km"]
        gain = (previous[1]-mean)/(k-previous[0]) if previous is not None else None
        run_rows.append(dict(k=k,rrh_count=len(rrhs),synthetic_count=int(rrhs.is_synthetic.sum()),
            area1_pools=quotas[0],area2_pools=quotas[1],area1_rrhs=int((zones==0).sum()),area2_rrhs=int((zones==1).sum()),
            boundary_snapped_rrhs=snapped,max_iter=max_iter,radius_constraint="none",coverage_repair="none",balancing="none",
            cross_territory_links=True,quantile_method="empirical inverse CDF (inverted_cdf)",
            global_mean_distance_km=mean,global_p95_distance_km=global_stats["p95_distance_km"],
            global_max_distance_km=global_stats["max_distance_km"],mean_distance_reduction_per_added_pool_km=gain,
            rtt_us_per_km=reference.zoned.RTT_US_PER_KM,**diagnostics,
            scenario_input=str(input_path.resolve()),scenario_sha256=hashes[input_path],kml_input=str(kml_path.resolve()),
            kml_sha256=hashes[kml_path],script_sha256=hashes[Path(__file__)],
            reference_script_sha256=hashes[Path(reference.__file__)],territorial_helper_sha256=hashes[Path(reference.zoned.__file__)]))
        previous = (k,mean)
        print(f"K={k}: quotas={quotas}, mean={mean:.3f} km, max={global_stats['max_distance_km']:.3f} km, "
              f"swaps={diagnostics['accepted_swaps']}, converged={diagnostics['local_search_converged']}",flush=True)
    if any(reference.fingerprint(p)!=digest for p,digest in hashes.items()):
        raise RuntimeError("An input or source script changed during the sweep")
    rows = pd.concat(rows_all,ignore_index=True)
    pools = pd.concat(pools_all,ignore_index=True)
    summary,runs = pd.DataFrame(stats_rows),pd.DataFrame(run_rows)
    directory = Path(output_dir) if output_dir is not None else Path(__file__).parent/"output/distance_cdf_k_sweep"
    s = int(rrhs.is_synthetic.sum())
    tag = f"k{ks[0]}-k{ks[-1]}_step{step}"+(f"_s{s}" if s else "")
    prefix = f"territory_k_sweep_{tag}"
    directory.mkdir(parents=True,exist_ok=True)
    outputs = []
    for frame,suffix in ((rows,"rrhs"),(pools,"pools"),(summary,"summary"),(runs,"runs")):
        path = directory/f"{prefix}_{suffix}.csv"
        frame.to_csv(path,index=False);outputs.append(path)
    figure = plot_cdf_overlay(rows,territories,ks)
    cdf_path = directory/f"{prefix}_cdf.png"
    figure.savefig(cdf_path,dpi=300,bbox_inches="tight");outputs.append(cdf_path)
    buffer = StringIO()
    with matplotlib.rc_context({"svg.fonttype":"none"}):
        figure.savefig(buffer,format="svg",bbox_inches="tight")
    plt.close(figure)
    svg = buffer.getvalue();svg = svg[svg.index("<svg"):]
    def image(fig,suffix,caption):
        path = directory/f"{prefix}_{suffix}.png"
        try:
            fig.savefig(path,dpi=300,bbox_inches="tight")
        finally:
            plt.close(fig)
        outputs.append(path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption,quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>'
    percentile_plot = image(plot_percentiles(summary,territories,ks),"percentiles","Vertical scales differ between territories to show their distance trends in detail.")
    marginal_plot = image(plot_marginal(runs),"marginal","Marginal gains compare independently optimized solutions; negative gains can reflect heuristic search differences.")
    wide = runs[["k","area1_pools","area2_pools","global_mean_distance_km","mean_distance_reduction_per_added_pool_km","local_search_converged"]].copy()
    indexed = summary.set_index(["k","territory_id"])
    for z in range(2):
        for field,label in (("p95_distance_km","P95"),("max_distance_km","maximum")):
            wide[f"Area {z+1} {label} [km]"] = [float(indexed.loc[(k,z),field]) if (k,z) in indexed.index else None for k in ks]
    wide = wide.rename(columns={"k":"K","area1_pools":"Area 1 pools","area2_pools":"Area 2 pools",
        "global_mean_distance_km":"Network mean distance [km]","mean_distance_reduction_per_added_pool_km":"Mean reduction / added pool [km]",
        "local_search_converged":"Local search converged"})
    def table(frame):
        return '<div class="table">'+frame.to_html(index=False,border=0,float_format=lambda v:f"{v:.4f}",na_rep="—")+'</div>'
    mapping = pd.DataFrame([dict(area=z+1,name=t["name"],area_km2=t["area_km2"],rrhs=int((zones==z).sum())) for z,t in enumerate(territories)])
    controls = ''.join(f'<label><input type="checkbox" class="k-toggle" data-k="{k}" checked>K={k}</label>' for k in ks)
    source_table = pd.DataFrame([dict(file=str(p.resolve()),sha256=digest) for p,digest in hashes.items()])
    nonconverged = runs.loc[~runs.local_search_converged,"k"].tolist()
    warning = f"Iteration limit reached before convergence for K={nonconverged}." if nonconverged else "All searches reached a single-swap local optimum within their territorial quotas."
    links = ''.join(f'<li><a href="{escape(p.name,quote=True)}">{escape(p.name)}</a></li>' for p in outputs)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Territorial K sweep — distance CDFs</title><style>body{{font:16px/1.6 system-ui;background:#f1f5f9;color:#182b42;margin:0}}main{{max-width:1500px;margin:auto;padding:24px}}header,section{{padding:24px;border-radius:12px;margin-bottom:24px;background:white}}header{{background:#123b61;color:white}}figure{{margin:24px 0}}img,.cdf svg{{width:100%;height:auto;display:block}}figcaption{{text-align:center;color:#526277}}.table{{overflow:auto}}table{{border-collapse:collapse;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#eaf1f8}}td{{overflow-wrap:anywhere}}.controls{{display:flex;flex-wrap:wrap;gap:8px 16px}}button{{padding:7px 12px;margin:8px 8px 8px 0;cursor:pointer}}label{{white-space:nowrap}}</style></head><body><main>
<header><h1>Territorial distance CDFs across K</h1><p>K={ks[0]} to {ks[-1]}, step {step} · {len(ks)} independently optimized deployments · {len(rrhs)} RRHs each</p></header>
<section><h2>Method</h2><p>This separate experiment reuses the unbounded territorial reference without changing its script or previous reports.
Each K receives proportional territorial pool quotas. Greedy BUILD and quota-preserving PAM minimize total nearest-pool distance.
No radius/RTT limits, coverage repair, load balancing or traffic weights are used. RRHs may connect across territory borders and are grouped by origin territory.</p>
{table(mapping)}<p>Boundary-snapped RRHs: {snapped}. {escape(warning)} These are heuristic local results, not globally optimal placement certificates.</p></section>
<section><h2>Combined CDFs</h2><p>There is one curve per K in each territory; samples from different K values are not pooled into one distribution.
Both panels share their distance scale and K color scale. Use the checkboxes to compare selected curves; the exported PNG always contains all K values.</p>
<div><button type="button" id="show-all">Show all</button><button type="button" id="show-reference">Show reference K</button><button type="button" id="hide-all">Hide all</button></div>
<div class="controls">{controls}</div><figure class="cdf">{svg}<figcaption>Nearest-pool distances before balancing, grouped by RRH origin.</figcaption></figure></section>
<section><h2>Percentiles versus K</h2><p>P90, P95 and P99 use the empirical inverse CDF. A P95 radius covers at least 95% of a territory’s RRHs with these reference sites; the observed maximum is needed for 100% nearest-pool coverage at the same sites.</p>{percentile_plot}</section>
<section><h2>Deployment size and marginal gains</h2><p>Increasing K adds pools. The distance benefit per added pool helps assess diminishing returns, but no deployment-cost model or required distance target has been specified; therefore this report does not declare a unique optimal K.</p>
{marginal_plot}<p>Independent heuristic solutions may have crossing CDFs and non-monotonic summaries. Even a lower network-wide distance objective need not reduce every territory’s P95 or maximum.</p>{table(wide)}</section>
<section><h2>Files and reproducibility</h2><p>Generated {now}. The CSVs consolidate RRH distances, pool sites, territorial percentiles and run diagnostics.
Propagation RTT is distance × {reference.zoned.RTT_US_PER_KM:g} µs/km; it is not an imposed constraint. All figures and controls work offline.</p>
<ul>{links}</ul><details><summary>Inputs and code fingerprints</summary>{table(source_table)}</details></section></main>
<script>
const boxes=Array.from(document.querySelectorAll('.k-toggle'));
function updateCurve(box){{document.querySelectorAll('[id^="cdf-k'+box.dataset.k+'-area"]').forEach(node=>node.style.display=box.checked?'':'none');}}
boxes.forEach(box=>box.addEventListener('change',()=>updateCurve(box)));
function selectCurves(test){{boxes.forEach(box=>{{box.checked=test(Number(box.dataset.k));updateCurve(box);}});}}
document.getElementById('show-all').addEventListener('click',()=>selectCurves(()=>true));
document.getElementById('hide-all').addEventListener('click',()=>selectCurves(()=>false));
document.getElementById('show-reference').addEventListener('click',()=>selectCurves(k=>k%5===0));
</script></body></html>"""
    path = directory/f"{prefix}_report.html"
    path.write_text(report,encoding="utf-8");outputs.append(path)
    return summary,runs,outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-min",type=int,default=20)
    parser.add_argument("--k-max",type=int,default=40)
    parser.add_argument("--step",type=int,default=1)
    parser.add_argument("--max-iter",type=int,default=500)
    parser.add_argument("--input",dest="input_path",type=Path)
    parser.add_argument("--kml",dest="kml_path",type=Path)
    parser.add_argument("--output-dir",type=Path)
    args = parser.parse_args()
    try:
        _,_,outputs = run_sweep(args.k_min,args.k_max,args.step,args.input_path,args.kml_path,args.output_dir,args.max_iter)
    except (OSError,ValueError,RuntimeError) as error:
        parser.error(str(error))
    print("HTML report:",outputs[-1])


if __name__=="__main__":
    main()
