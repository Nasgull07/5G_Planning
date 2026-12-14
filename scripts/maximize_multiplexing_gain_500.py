#!/usr/bin/env python3
"""Run the repository's existing 500-RRH multiplexing-gain workflow."""

from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from traffic_balancing.scripts.multiplexing_gain_balancing import (
    CAPACITY_UNITS,
    DEFAULT_FIXED_ASSIGNMENTS_DIR,
    DEFAULT_FIXED_TRAFFIC_ASSIGNMENTS_FILE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PROFILE_FILE,
    DEFAULT_RELOCATED_ASSIGNMENTS_FILE,
    DEFAULT_RELOCATED_LAYOUT_FILE,
    DEFAULT_RESULT_DIR,
    DEFAULT_SCHEDULE_FILE,
    POOL_COUNTS,
    run_multiplexing_gain_experiments,
)

DEFAULT_SCENARIO_FILE = (
    PROJECT_ROOT
    / "traffic_characterization"
    / "results"
    / "scenario_sites_traffic_random.csv"
)

REPORT_FIGURES = (
    ("multiplexing_gain_by_k.png", "Global multiplexing gain across pool counts"),
    ("fixed_vs_relocated_mg_k35.png", "Fixed and relocated K=35 comparison"),
    ("pool_mg_comparison_fixed_k35.png", "Per-pool multiplexing gain: fixed K=35"),
    ("pool_mg_comparison_relocated_k35.png", "Per-pool multiplexing gain: relocated K=35"),
)


def write_html_report(
    results: dict,
    report_path: Path,
    figure_dir: Path,
    result_dir: Path,
) -> None:
    """Write a browsable summary with results tables and links to generated figures."""
    sections = []
    for key, title in (
        ("fixed_summary", "Fixed BBU pools"),
        ("relocated_summary", "Relocated BBU pools (K=35)"),
    ):
        frame = results.get(key)
        if frame is not None:
            table = frame.to_html(
                index=False,
                border=0,
                classes="data",
                float_format=lambda value: format(value, ".4f"),
            )
            sections.append(
                f"<section><h2>{html.escape(title)}</h2>"
                f"{table}</section>"
            )

    figures = []
    for filename, title in REPORT_FIGURES:
        image_path = figure_dir / filename
        if image_path.is_file():
            relative_path = Path(os.path.relpath(
                image_path.resolve(), report_path.parent.resolve()
            )).as_posix()
            figures.append(
                f"<figure><img src='{html.escape(relative_path, quote=True)}' "
                f"alt='{html.escape(title, quote=True)}'>"
                f"<figcaption>{html.escape(title)}</figcaption></figure>"
            )

    result_files = (
        ("fixed_mg_summary.csv", "Fixed-pool summary CSV"),
        ("relocated_k35_mg_summary.csv", "Relocated K=35 summary CSV"),
        ("rrh_assignments_fixed_mg_comparison.csv", "Fixed-pool RRH assignments"),
        ("rrh_assignments_relocated_k35_mg_comparison.csv", "Relocated K=35 RRH assignments"),
        ("bbu_pool_mg_metrics_fixed.csv", "Fixed per-pool metrics"),
        ("bbu_pool_mg_metrics_relocated_k35.csv", "Relocated per-pool metrics"),
        ("bbu_traffic_by_pool_10min_mg_comparison.csv", "Fixed 10-minute pool profiles"),
        ("relocated_for_mg_pool_locations_k35.csv", "MG-optimized pool locations"),
    )
    links = []
    for filename, title in result_files:
        file_path = result_dir / filename
        if file_path.is_file():
            relative_path = Path(os.path.relpath(
                file_path.resolve(), report_path.parent.resolve()
            )).as_posix()
            links.append(
                f"<li><a href='{html.escape(relative_path, quote=True)}'>"
                f"{html.escape(title)}</a></li>"
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "<!doctype html>\n"
        "<html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>500-RRH Multiplexing Gain Results</title>"
        "<style>"
        "body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:2rem auto;"
        "padding:0 1rem;color:#243041;background:#f7f8fa}"
        "h1,h2{color:#243b53}section,.panel{background:white;padding:1rem 1.25rem;"
        "margin:1rem 0;border-radius:8px;box-shadow:0 1px 5px #0001}"
        ".data{border-collapse:collapse;width:100%;font-size:.9rem;display:block;"
        "overflow-x:auto}.data th,.data td{padding:.5rem .65rem;border-bottom:1px solid #e5e9ef;"
        "text-align:left;white-space:nowrap}.data th{background:#edf2f7}"
        ".figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));"
        "gap:1rem}figure{background:white;margin:0;padding:.75rem;border-radius:8px}"
        "figure img{width:100%;height:auto}figcaption{padding:.5rem;font-weight:600}"
        "a{color:#1769aa}"
        "</style></head><body>"
        "<h1>500-RRH Multiplexing Gain Results</h1>"
        "<p>Results use 500 RRHs and weekday traffic profiles sampled every 10 minutes. "
        "Gain and capacity figures are planning-model outputs.</p>"
        + "".join(sections)
        + ("<section><h2>Figures</h2><div class='figures'>"
           + "".join(figures) + "</div></section>" if figures else "")
        + ("<section><h2>Downloadable result files</h2><ul>"
           + "".join(links) + "</ul></section>" if links else "")
        + "</body></html>\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "fixed", "relocated"),
        default="all",
        help="Run fixed pools, relocated K=35 pools, or both.",
    )
    parser.add_argument(
        "--k-pools",
        type=int,
        nargs="+",
        default=list(POOL_COUNTS),
        help="Pool counts to evaluate in fixed mode.",
    )
    parser.add_argument(
        "--max-pool-capacity",
        type=float,
        default=None,
        help="Optional per-pool capacity ceiling across all 10-minute slots.",
    )
    parser.add_argument(
        "--capacity-unit",
        choices=CAPACITY_UNITS,
        default="gb_per_10min",
        help="Unit for --max-pool-capacity.",
    )
    parser.add_argument(
        "--relocate-for-mg",
        action="store_true",
        help="Also optimize pool locations for multiplexing gain at K=35.",
    )
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIO_FILE)
    parser.add_argument("--schedule-file", type=Path, default=DEFAULT_SCHEDULE_FILE)
    parser.add_argument("--profile-file", type=Path, default=DEFAULT_PROFILE_FILE)
    parser.add_argument(
        "--fixed-assignments-dir",
        type=Path,
        default=DEFAULT_FIXED_ASSIGNMENTS_DIR,
    )
    parser.add_argument(
        "--fixed-traffic-assignments-file",
        type=Path,
        default=DEFAULT_FIXED_TRAFFIC_ASSIGNMENTS_FILE,
    )
    parser.add_argument(
        "--relocated-layout-file",
        type=Path,
        default=DEFAULT_RELOCATED_LAYOUT_FILE,
    )
    parser.add_argument(
        "--relocated-assignments-file",
        type=Path,
        default=DEFAULT_RELOCATED_ASSIGNMENTS_FILE,
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="HTML report path (default: <output-dir>/multiplexing_gain_500_report.html).",
    )
    args = parser.parse_args()

    results = run_multiplexing_gain_experiments(
        mode=args.mode,
        k_values=tuple(args.k_pools),
        max_pool_capacity=args.max_pool_capacity,
        capacity_unit=args.capacity_unit,
        relocate_for_mg=args.relocate_for_mg,
        scenario_file=args.scenario_file,
        schedule_file=args.schedule_file,
        profile_file=args.profile_file,
        fixed_assignments_dir=args.fixed_assignments_dir,
        fixed_traffic_assignments_file=args.fixed_traffic_assignments_file,
        relocated_layout_file=args.relocated_layout_file,
        relocated_assignments_file=args.relocated_assignments_file,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
    )
    report_path = args.html_report or (
        args.output_dir / "multiplexing_gain_500_report.html"
    )
    write_html_report(results, report_path, args.output_dir, args.result_dir)
    print("500-RRH multiplexing-gain workflow complete.")
    if "fixed_summary" in results:
        print(f"Fixed-pool rows: {len(results['fixed_summary'])}")
    if "relocated_summary" in results:
        print(f"Relocated-pool rows: {len(results['relocated_summary'])}")
    print(f"Results: {args.result_dir.resolve()}")
    print(f"Figures: {args.output_dir.resolve()}")
    print(f"HTML report: {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
