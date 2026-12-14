#!/usr/bin/env python3
"""Run territorial balanced placement for several K values and write an HTML summary.

Uses the existing territorial prototype unchanged: proportional quotas, balanced
mode, weight 500, cross-territory links, no transfer of pool quotas between areas.
Area 1 is the smaller polygon (metropolitan for the current KML), Area 2 the rest.
Failed/timeout runs are recorded and the remaining K values are still attempted.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from pyproj import Transformer

if __package__:
    from . import bbu_initial_assignment_kmedian as prototype
else:
    import bbu_initial_assignment_kmedian as prototype


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_outputs(folder, k, rrhs, zones, quotas, X, metro_km, surroundings_km):
    s = int(rrhs.is_synthetic.sum())
    tag = f"k{k}"+(f"_s{s}" if s else "")+"_zoned_balanced_kmedian"
    assignment_file = folder/f"rrh_bbu_{tag}_assignments.csv"
    pool_file = folder/f"bbu_pool_{tag}_locations.csv"
    for name in (f"rrh_bbu_{tag}_assignments_map.html", f"territory_load_summary_{tag}.csv"):
        if not (folder/name).is_file():
            raise FileNotFoundError(f"Missing expected placement output: {name}")
    assignments = pd.read_csv(assignment_file)
    pools = pd.read_csv(pool_file)
    if (len(assignments)!=len(rrhs) or assignments.rrh_id.tolist()!=rrhs.rrh_id.tolist()
            or len(pools)!=k or pools.bbu_pool.duplicated().any()):
        raise ValueError("Output does not preserve all RRHs and exactly K distinct pools")
    if not np.allclose(assignments[["latitude","longitude"]], rrhs[["latitude","longitude"]], rtol=0, atol=1e-8):
        raise ValueError("Output coordinates differ from the input scenario")
    if not np.array_equal(assignments.territory_id.to_numpy(), zones):
        raise ValueError("Output territory classification differs from the KML")
    if np.bincount(pools.territory_id.to_numpy(), minlength=2).tolist()!=list(quotas):
        raise ValueError("Output pool quotas differ from the proportional allocation")
    limits = np.where(zones==0, metro_km, surroundings_km)
    tr = Transformer.from_crs("EPSG:4326", "EPSG:25831", always_xy=True)
    centers = np.column_stack(tr.transform(pools.longitude.to_numpy(), pools.latitude.to_numpy()))
    choices = pools.set_index("bbu_pool").index.get_indexer(assignments.bbu_pool)
    if (choices<0).any():
        raise ValueError("An assignment references an unknown pool")
    distances = np.linalg.norm(X-centers[choices], axis=1)/1000
    if (not np.allclose(distances, assignments.distance_to_bbu_km, rtol=0, atol=1e-8)
            or not np.allclose(assignments.max_allowed_distance_km, limits)
            or (distances>limits+1e-9).any()
            or not np.allclose(assignments.latency_rtt_us, distances*prototype.RTT_US_PER_KM)):
        raise ValueError("Output violates the territorial distance/RTT model")
    counts = np.bincount(choices, minlength=k)
    if not np.array_equal(counts, pools.num_assigned_rrhs):
        raise ValueError("Pool counts disagree with the exported RRH assignments")
    return dict(rrh_count=len(rrhs), served_rrhs=len(rrhs),
        uncovered_metropolitan_search=0, uncovered_surroundings_search=0,
        metropolitan_pool_quota=quotas[0], surroundings_pool_quota=quotas[1],
        min_rrhs_per_pool=int(counts.min()), max_rrhs_per_pool=int(counts.max()),
        count_cv=float(counts.std()/counts.mean()), mean_rtt_us=float(assignments.latency_rtt_us.mean()),
        max_metropolitan_rtt_us=float(assignments.loc[zones==0,"latency_rtt_us"].max()) if (zones==0).any() else None,
        max_surroundings_rtt_us=float(assignments.loc[zones==1,"latency_rtt_us"].max()) if (zones==1).any() else None,
        map_filename=f"rrh_bbu_{tag}_assignments_map.html")


def write_report(frame, directory, tag, metro_km, surroundings_km, sources):
    shown = frame[["k","status","served_rrhs","uncovered_metropolitan_search","uncovered_surroundings_search",
                   "count_cv","mean_rtt_us","max_metropolitan_rtt_us","max_surroundings_rtt_us"]].copy()
    shown.columns = ["K","Status","RRHs served","Uncovered metro (failed search)","Uncovered surroundings (failed search)",
                     "Count CV","Mean RTT [µs]","Maximum metro RTT [µs]","Maximum surroundings RTT [µs]"]
    links = []
    for row in frame.to_dict("records"):
        k = row["k"]
        links.append(f'<li><a href="k{k}_execution.log">K={k}: execution log</a></li>')
        if row["status"]=="complete":
            path = f"BBU-pool-allocation_k{k}_zoned_balanced/{row['map_filename']}"
            links.append(f'<li><a href="{escape(path, quote=True)}">K={k}: assignment map</a></li>')
    def table(data):
        return '<div class="table">'+data.to_html(index=False, border=0, float_format=lambda x:f"{x:.3f}", na_rep="—")+'</div>'
    provenance = pd.DataFrame([dict(file=str(path), sha256=digest) for path,digest in sources.items()])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Territorial placement experiment</title><style>body{{font:16px/1.6 system-ui;margin:32px;color:#182b42}}.table{{overflow:auto}}table{{border-collapse:collapse}}th,td{{padding:9px;border-bottom:1px solid #ddd}}th{{background:#eaf1f8}}td{{overflow-wrap:anywhere}}</style></head><body>
<h1>Territorial experiment: metropolitan {metro_km:g} km, surroundings {surroundings_km:g} km</h1>
<p>Balanced mode, weight 500, proportional pool quotas, cross-territory connections and no transfer of quotas between areas.
Limits follow the RRH’s origin territory: {metro_km*prototype.RTT_US_PER_KM:g} µs and {surroundings_km*prototype.RTT_US_PER_KM:g} µs respectively,
using {prototype.RTT_US_PER_KM:g} µs/km. Area numbering follows increasing KML polygon size.</p>
<p>Successful runs preserve all RRHs and satisfy the distance/RTT limits. Failed runs export no current placement;
uncovered counts describe the failed greedy search and do not prove mathematical infeasibility. A timeout is not a coverage conclusion.
Any pre-existing case files are linked only if the current run succeeds and passes validation.</p>
{table(shown)}<h2>Diagnostics</h2>{table(frame[['k','status','diagnostic']])}
<h2>Maps and logs</h2><ul>{''.join(links)}</ul><p><a href="{tag}_summary.csv">Summary CSV</a></p>
<h2>Reproducibility</h2><p>Generated {stamp}. Each log records the command. Input and script fingerprints:</p>{table(provenance)}</body></html>"""
    path = directory/f"{tag}_report.html"
    path.write_text(document, encoding="utf-8")
    return path


def run_experiment(ks, metro_km, surroundings_km, input_path=None, kml_path=None, output_dir=None, timeout=300.):
    if (not ks or len(set(ks))!=len(ks) or any(k<1 for k in ks)
            or not np.isfinite([metro_km,surroundings_km,timeout]).all()
            or min(metro_km,surroundings_km,timeout)<=0):
        raise ValueError("Select distinct positive K values, positive finite radii and a positive timeout")
    root = prototype.find_project_root(Path(__file__))
    input_path = (Path(input_path) if input_path is not None else root/"data/processed/scenario_sites.csv").resolve()
    kml_path = (Path(kml_path) if kml_path is not None else root/"data/input/separated_area.kml").resolve()
    script = Path(prototype.__file__).resolve()
    sources = {path:fingerprint(path) for path in (input_path,kml_path,script)}
    rrhs = prototype.load_rrhs(str(input_path))
    tr = Transformer.from_crs("EPSG:4326","EPSG:25831",always_xy=True)
    X = np.column_stack(tr.transform(rrhs.longitude.to_numpy(),rrhs.latitude.to_numpy()))
    territories = prototype.load_territories_from_kml(kml_path,tr)
    zones, _ = prototype.classify_rrhs_by_territories(X,territories)
    tag = f"metro{metro_km:g}km_surroundings{surroundings_km:g}km".replace(".","p")
    directory = (Path(output_dir) if output_dir is not None else Path(__file__).parent/"output"/tag).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    rows = []
    for k in sorted(ks):
        quotas = prototype.compute_proportional_quotas(zones,k)
        final = directory/f"BBU-pool-allocation_k{k}_zoned_balanced"
        log = directory/f"k{k}_execution.log"
        row = dict(k=k,balance_weight=500.,status="failed",exit_code=None,rrh_count=len(rrhs),served_rrhs=None,
            uncovered_metropolitan_search=None,uncovered_surroundings_search=None,
            metropolitan_pool_quota=quotas[0],surroundings_pool_quota=quotas[1],
            min_rrhs_per_pool=None,max_rrhs_per_pool=None,count_cv=None,mean_rtt_us=None,
            max_metropolitan_rtt_us=None,max_surroundings_rtt_us=None,map_filename="",diagnostic="")
        print(f"START K={k}: metropolitan {metro_km:g} km; surroundings {surroundings_km:g} km",flush=True)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f".k{k}-",dir=directory) as temporary:
            folder = Path(temporary)
            command = [sys.executable,"-u",str(script),"-k",str(k),"--input_path",str(input_path),"--kml_path",str(kml_path),
                "--assignment_mode","balanced","--balance_weight","500","--area1_max_distance_km",str(metro_km),
                "--area2_max_distance_km",str(surroundings_km),"--output_dir",str(folder)]
            with log.open("w",encoding="utf-8") as destination:
                destination.write("Command: "+shlex.join(command)+"\n\n");destination.flush()
                try:
                    result = subprocess.run(command,stdout=destination,stderr=subprocess.STDOUT,timeout=timeout)
                    row["exit_code"] = result.returncode
                    if result.returncode==0:
                        try:
                            row.update(validate_outputs(folder,k,rrhs,zones,quotas,X,metro_km,surroundings_km))
                        except (OSError,ValueError,KeyError) as error:
                            row["diagnostic"] = f"Output validation failed: {error}"
                        else:
                            final.mkdir(parents=True,exist_ok=True)
                            for path in folder.iterdir():
                                path.replace(final/path.name)
                            row["status"] = "complete"
                except subprocess.TimeoutExpired:
                    row["status"] = "timeout"
                    row["diagnostic"] = f"Exceeded {timeout:g} seconds; feasibility unknown"
            if row["status"]=="failed" and not row["diagnostic"]:
                text = log.read_text()
                match = re.search(r"Uncovered RRHs\s*->\s*Area 1:\s*(\d+),\s*Area 2:\s*(\d+)",text)
                if match:
                    row["uncovered_metropolitan_search"],row["uncovered_surroundings_search"] = map(int,match.groups())
                row["diagnostic"] = next((line.split("error:",1)[1].strip() for line in text.splitlines() if "error:" in line),
                                         "\n".join(text.splitlines()[-4:]))
        row["elapsed_seconds"] = round(time.monotonic()-started,2)
        rows.append(row)
        pd.DataFrame(rows).to_csv(directory/f"{tag}_summary.csv",index=False)
        print(f"K={k}: {row['status']}"+(f"; served={row['served_rrhs']}; CV={row['count_cv']:.6f}" if row["status"]=="complete" else "; "+row["diagnostic"]),flush=True)
    if any(fingerprint(path)!=digest for path,digest in sources.items()):
        raise RuntimeError("A source input or placement script changed during execution")
    frame = pd.DataFrame(rows)
    report = write_report(frame,directory,tag,metro_km,surroundings_km,sources)
    print("HTML report:",report,flush=True)
    return frame,report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k",nargs="+",type=int,default=[30,35,40])
    parser.add_argument("--metro-km",type=float,required=True)
    parser.add_argument("--surroundings-km",type=float,required=True)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--kml",type=Path)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--timeout",type=float,default=300.)
    args = parser.parse_args()
    try:
        frame,_ = run_experiment(args.k,args.metro_km,args.surroundings_km,args.input,args.kml,args.output_dir,args.timeout)
    except (OSError,ValueError,RuntimeError) as error:
        parser.error(str(error))
    if not frame.status.eq("complete").all():
        raise SystemExit(1)


if __name__=="__main__":
    main()
