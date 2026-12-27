#!/usr/bin/env python3
"""Compare distance-only and RRH-count-balanced BBU deployment within two areas."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Patch
from pyproj import Transformer

if __package__:
    from .cmp_01_area_distance_comparison import (
        AREA_COLORS,
        AREA_LIMITS_KM,
        DEFAULT_BOUNDARY,
        analyze_scenario,
        create_scaled_pool_map,
        select_area_constrained_medoids,
    )
    from .util_bbu_average_distance import (
        DEFAULT_INPUT,
        POOL_COUNTS,
        load_scenario_rrhs,
        pairwise_distances,
    )
    from .alg_01_distance_delay_kmedian import (
        _run_joint_load_aware_swap,
        assign_rrhs_to_pools,
        classify_rrhs_by_territories,
        compute_proportional_quotas,
        k_medoids_kmedian_zoned,
        load_territories_from_kml,
    )
else:
    from cmp_01_area_distance_comparison import (
        AREA_COLORS,
        AREA_LIMITS_KM,
        DEFAULT_BOUNDARY,
        analyze_scenario,
        create_scaled_pool_map,
        select_area_constrained_medoids,
    )
    from util_bbu_average_distance import (
        DEFAULT_INPUT,
        POOL_COUNTS,
        load_scenario_rrhs,
        pairwise_distances,
    )
    from alg_01_distance_delay_kmedian import (
        _run_joint_load_aware_swap,
        assign_rrhs_to_pools,
        classify_rrhs_by_territories,
        compute_proportional_quotas,
        k_medoids_kmedian_zoned,
        load_territories_from_kml,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS = PROJECT_ROOT / "scripts_final" / "outputs" / "area_load_balance_comparison"
DEFAULT_RESULTS = PROJECT_ROOT / "scripts_final" / "results" / "area_load_balance_comparison"
DISTANCE_ONLY = "Area split, nearest-pool assignment"
RRH_COUNT_BALANCED = "Area split, RRH-count balanced"
SCENARIOS = (DISTANCE_ONLY, RRH_COUNT_BALANCED)
SCENARIO_COLORS = {
    DISTANCE_ONLY: "#2878b5",
    RRH_COUNT_BALANCED: "#e38b24",
}
POOL_COLORS = ("#2878b5", "#e38b24", "#2a9d68", "#d34e8c", "#7056a8")


def select_rrh_count_balanced_area_medoids(
    coordinates,
    zone_ids,
    quotas,
    max_dist_per_rrh_m,
    balance_weight=150.0,
):
    """Run the existing zoned, weighted k-median selector with a feasible fallback."""
    try:
        selected = np.asarray(
            k_medoids_kmedian_zoned(
                X=coordinates,
                zone_ids=zone_ids,
                zone_quotas=quotas,
                max_dist_per_rrh_m=max_dist_per_rrh_m,
                assignment_mode="balanced",
                balance_weight=balance_weight,
            ),
            dtype=int,
        )
    except ValueError as error:
        if not str(error).startswith("No feasible placement found"):
            raise
        print(
            "  RRH-count-balanced selector's initial placement was infeasible; "
            "starting its weighted swaps from the verified distance-only placement."
        )
        selected = select_area_constrained_medoids(
            coordinates,
            zone_ids,
            quotas,
            max_dist_per_rrh_m,
        )
        selected = _run_joint_load_aware_swap(
            D=pairwise_distances(coordinates),
            selected=selected,
            zone_ids=zone_ids,
            max_dist_per_rrh_m=max_dist_per_rrh_m,
            balance_weight=balance_weight,
            max_extra_distance_m=None,
        )

    if not np.array_equal(
        np.bincount(zone_ids[selected], minlength=len(quotas)),
        quotas,
    ):
        raise ValueError("RRH-count-balanced placement did not preserve proportional area quotas.")
    nearest_distances = np.min(
        pairwise_distances(coordinates)[:, selected],
        axis=1,
    )
    if np.any(nearest_distances > max_dist_per_rrh_m + 1e-6):
        raise ValueError("RRH-count-balanced placement exceeds an RRH's area distance limit.")
    return selected


def assign_area_rrh_count_balanced_rrhs(
    rrhs,
    coordinates,
    zone_ids,
    territories,
    medoids,
    max_dist_per_rrh_m,
):
    rrhs_with_territories = rrhs.copy()
    rrhs_with_territories["territory_id"] = zone_ids + 1
    rrhs_with_territories["territory_name"] = [
        territories[zone_id]["name"] for zone_id in zone_ids
    ]
    assignments, pool_loads = assign_rrhs_to_pools(
        rrhs=rrhs_with_territories,
        X=coordinates,
        selected_indices=list(map(int, medoids)),
        max_dist_per_rrh_m=max_dist_per_rrh_m,
        assignment_mode="balanced",
        max_extra_distance_m=None,
    )
    return assignments, pool_loads


def attach_assignments(rrh_table, pool_table, assignments, pool_loads):
    if not np.array_equal(
        assignments["nearest_bbu_pool"].astype(str).to_numpy(),
        rrh_table["nearest_bbu_pool"].astype(str).to_numpy(),
    ):
        raise ValueError("Nearest-pool ordering differs between the comparison and balancer.")

    rrh_table = rrh_table.copy()
    pool_table = pool_table.copy()
    rrh_table["assigned_bbu_pool"] = assignments["bbu_pool"].astype(str).to_numpy()
    rrh_table["assigned_bbu_area_id"] = assignments["bbu_territory"].map(
        dict(zip(pool_table["bbu_area"], pool_table["bbu_area_id"]))
    ).to_numpy()
    rrh_table["assigned_distance_km"] = assignments["distance_to_bbu_km"].to_numpy()
    rrh_table["reassigned_for_balance"] = assignments[
        "reassigned_for_balance"
    ].to_numpy()
    rrh_table["distance_penalty_km"] = assignments["distance_penalty_km"].to_numpy()
    rrh_table["cross_area_assigned_link"] = assignments[
        "cross_territory_link"
    ].to_numpy()
    rrh_count_by_pool = dict(zip(
        pool_loads["bbu_pool"].astype(str),
        pool_loads["num_assigned_rrhs"].astype(int),
    ))
    pool_table["assigned_rrh_count"] = (
        pool_table["bbu_pool"].map(rrh_count_by_pool).astype(int)
    )
    if pool_table["assigned_rrh_count"].sum() != len(rrh_table):
        raise ValueError("Balanced assignments do not account for every RRH.")
    return rrh_table, pool_table


def summarize_scenario(
    pool_count,
    scenario_name,
    rrh_table,
    pool_table,
    area_limits_km,
    zone_ids,
    balance_weight,
):
    rows = []
    for area_id in (1, 2, 0):
        if area_id:
            rrh_mask = rrh_table["rrh_area_id"].to_numpy() == area_id
            pool_mask = pool_table["bbu_area_id"].to_numpy() == area_id
            area_label = f"Area {area_id}"
        else:
            rrh_mask = np.ones(len(rrh_table), dtype=bool)
            pool_mask = np.ones(len(pool_table), dtype=bool)
            area_label = "All RRHs"

        distances = rrh_table.loc[rrh_mask, "assigned_distance_km"].to_numpy(dtype=float)
        nearest_distances = rrh_table.loc[
            rrh_mask,
            "distance_to_nearest_bbu_km",
        ].to_numpy(dtype=float)
        loads = pool_table.loc[pool_mask, "assigned_rrh_count"].to_numpy(dtype=int)
        limits = np.asarray(area_limits_km, dtype=float)[zone_ids[rrh_mask]]
        mean_load = float(loads.mean())
        load_std = float(loads.std(ddof=0))
        rows.append({
            "pool_count": pool_count,
            "scenario": scenario_name,
            "area": area_label,
            "area_rrh_count": int(rrh_mask.sum()),
            "area_bbu_count": int(pool_mask.sum()),
            "mean_assigned_distance_km": float(distances.mean()),
            "median_assigned_distance_km": float(np.median(distances)),
            "p95_assigned_distance_km": float(np.quantile(distances, 0.95)),
            "max_assigned_distance_km": float(distances.max()),
            "mean_nearest_distance_km": float(nearest_distances.mean()),
            "rrhs_exceeding_area_limit": int((distances > limits + 1e-9).sum()),
            "mean_rrhs_per_bbu": mean_load,
            "min_rrhs_per_bbu": int(loads.min()),
            "max_rrhs_per_bbu": int(loads.max()),
            "rrh_count_range": int(loads.max() - loads.min()),
            "std_rrhs_per_bbu": load_std,
            "rrh_count_cv_pct": float(load_std / mean_load * 100) if mean_load else 0.0,
            "rrhs_reassigned_for_rrh_count_balance": int(
                rrh_table.loc[rrh_mask, "reassigned_for_balance"].sum()
            ),
            "mean_distance_penalty_km": float(
                rrh_table.loc[rrh_mask, "distance_penalty_km"].mean()
            ),
            "rrh_count_balance_weight": (
                balance_weight if scenario_name == RRH_COUNT_BALANCED else 0.0
            ),
        })
    return rows


def create_rrh_count_distribution_plot(loads_by_scenario, output_path):
    figure, axes = plt.subplots(
        1,
        len(POOL_COUNTS),
        figsize=(19, 5.8),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    for index, (axis, pool_count) in enumerate(zip(axes, POOL_COUNTS)):
        values = [loads_by_scenario[(name, pool_count)] for name in SCENARIOS]
        boxes = axis.boxplot(
            values,
            positions=(1, 2),
            widths=0.62,
            patch_artist=True,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "#333333",
                "markersize": 4,
            },
            medianprops={"color": "#222222", "linewidth": 1.3},
        )
        for box, name in zip(boxes["boxes"], SCENARIOS):
            box.set_facecolor(SCENARIO_COLORS[name])
            box.set_alpha(0.72)
        axis.set_xticks((1, 2), ("Nearest-pool\nassignment", "RRH-count\nbalanced"))
        axis.set_title(f"K={pool_count}", fontweight="bold")
        axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        if index == 0:
            axis.set_ylabel("RRHs assigned per BBU pool")
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    figure.suptitle(
        "RRHs assigned per BBU pool: nearest-pool assignment vs RRH-count balancing",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_rrh_count_spread_plot(summary, output_path):
    metrics = (
        ("std_rrhs_per_bbu", "Standard deviation of RRHs per pool"),
        ("rrh_count_range", "Maximum minus minimum RRHs per pool"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    for axis, (column, title) in zip(axes, metrics):
        for scenario_name in SCENARIOS:
            rows = summary[
                (summary["scenario"] == scenario_name)
                & (summary["area"] == "All RRHs")
            ].sort_values("pool_count")
            axis.plot(
                rows["pool_count"],
                rows[column],
                marker="o",
                linewidth=2,
                color=SCENARIO_COLORS[scenario_name],
                label=scenario_name,
            )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Number of BBU pools")
        axis.set_xticks(POOL_COUNTS)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Variation in RRH count per pool")
    axes[1].legend(loc="best", frameon=True, facecolor="white", fontsize=8)
    figure.suptitle(
        "RRH-count variation before and after balancing",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_distance_plot(summary, output_path):
    area_specs = (("Area 1", "Area 1"), ("Area 2", "Area 2"), ("All RRHs", "All RRHs"))
    distance_series = (
        (DISTANCE_ONLY, "mean_assigned_distance_km", "Distance-only: assigned", "-", DISTANCE_ONLY),
        (
            RRH_COUNT_BALANCED,
            "mean_nearest_distance_km",
            "RRH-count balanced: nearest",
            "-",
            RRH_COUNT_BALANCED,
        ),
        (
            RRH_COUNT_BALANCED,
            "mean_assigned_distance_km",
            "RRH-count balanced: assigned",
            "--",
            RRH_COUNT_BALANCED,
        ),
    )
    figure, axes = plt.subplots(
        1,
        len(area_specs),
        figsize=(17, 5.5),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    for axis, (area_label, title) in zip(axes, area_specs):
        for scenario_name, metric, label, linestyle, color_scenario in distance_series:
            rows = summary[
                (summary["scenario"] == scenario_name)
                & (summary["area"] == area_label)
            ].sort_values("pool_count")
            axis.plot(
                rows["pool_count"],
                rows[metric],
                marker="o",
                linewidth=2,
                linestyle=linestyle,
                color=SCENARIO_COLORS[color_scenario],
                label=label,
            )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Number of BBU pools")
        axis.set_xticks(POOL_COUNTS)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Mean distance to nearest / assigned BBU pool (km)")
    axes[-1].legend(loc="best", frameon=True, facecolor="white", fontsize=8)
    figure.suptitle(
        "Nearest-pool distance vs actual assigned-link distance (limits remain 2/5 km)",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_distance_cdf(rrh_data, territories, output_path):
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(19, 5.7),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    panel_specs = (("Area 1", 1), ("Area 2", 2), ("All RRHs", 0))
    for axis, (area_label, area_id) in zip(axes, panel_specs):
        if area_id:
            area_name = territories[area_id - 1]["name"]
            axis.set_title(f"{area_label}: {area_name}", loc="left", fontweight="bold")
        else:
            axis.set_title("All RRHs", loc="left", fontweight="bold")
        for color, pool_count in zip(POOL_COLORS, POOL_COUNTS):
            for scenario_name, linestyle in (
                (DISTANCE_ONLY, "-"),
                (RRH_COUNT_BALANCED, "--"),
            ):
                selected = (
                    (rrh_data["pool_count"] == pool_count)
                    & (rrh_data["scenario"] == scenario_name)
                )
                if area_id:
                    selected &= rrh_data["rrh_area_id"] == area_id
                distances = np.sort(
                    rrh_data.loc[selected, "assigned_distance_km"].to_numpy(dtype=float)
                )
                cumulative = np.arange(1, len(distances) + 1) / len(distances)
                axis.step(
                    distances,
                    cumulative,
                    where="post",
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.5,
                )
        axis.set_xlabel("Distance to assigned BBU pool (km)")
        axis.set_ylim(0, 1.02)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("Cumulative proportion of RRHs")
    pool_handles = [
        Line2D([0], [0], color=color, linewidth=2, label=f"K={count}")
        for color, count in zip(POOL_COLORS, POOL_COUNTS)
    ]
    scenario_handles = [
        Line2D([0], [0], color="#333333", linestyle="-", label="Distance only"),
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            label="RRH-count balanced",
        ),
    ]
    axes[0].legend(handles=pool_handles, loc="lower right", fontsize=8, frameon=True)
    axes[-1].legend(handles=scenario_handles, loc="lower right", fontsize=8, frameon=True)
    figure.suptitle(
        "Assigned-distance CDF: nearest-pool assignment vs RRH-count balancing",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_pool_rrh_count_detail(pool_tables, pool_count, territories, output_path):
    figure_width = max(15, pool_count * 0.42)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(figure_width, 11),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    for axis, scenario_name in zip(axes, SCENARIOS):
        table = pool_tables[scenario_name]
        positions = np.arange(len(table))
        counts = table["assigned_rrh_count"].to_numpy(dtype=int)
        colors = [
            AREA_COLORS[int(area_id) - 1]
            for area_id in table["bbu_area_id"]
        ]
        bars = axis.bar(
            positions,
            counts,
            color=colors,
            edgecolor="white",
            linewidth=0.4,
        )
        axis.bar_label(bars, padding=2, fontsize=7)
        axis.axhline(
            counts.mean(),
            color="#333333",
            linestyle="--",
            linewidth=1.2,
        )
        axis.set_xticks(
            positions,
            table["bbu_pool"],
            rotation=60,
            ha="right",
            fontsize=7,
        )
        axis.set_ylabel("Assigned RRHs")
        axis.set_title(scenario_name, loc="left", fontweight="bold")
        axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        area_names = (
            table.groupby("bbu_area_id")["bbu_area"]
            .first()
            .reindex([1, 2], fill_value="")
        )
        axis.legend(
            handles=[
                Patch(
                    facecolor=AREA_COLORS[index],
                    label=f"Area {index + 1}: {area_names.loc[index + 1]}",
                )
                for index in range(2)
            ] + [
                Line2D(
                    [0],
                    [0],
                    color="#333333",
                    linestyle="--",
                    label=f"Mean: {counts.mean():.1f} RRHs per pool",
                )
            ],
            loc="upper right",
            fontsize=8,
        )
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[-1].set_xlabel("BBU pool")
    figure.suptitle(
        f"RRHs assigned to each BBU pool (K={pool_count})",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_rrh_pool_options_detail(
    rrh_tables,
    coordinates,
    pool_count,
    output_path,
):
    spatial_order = np.lexsort((coordinates[:, 1], coordinates[:, 0]))
    x_positions = np.arange(len(spatial_order))
    identifiers = rrh_tables[DISTANCE_ONLY]["rrh_id"].astype(str).to_numpy()[
        spatial_order
    ]
    tick_step = max(1, int(np.ceil(len(identifiers) / 35)))
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(24, 9),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    for axis, scenario_name in zip(axes, SCENARIOS):
        counts = rrh_tables[scenario_name][
            "num_connectable_bbu_pools"
        ].to_numpy(dtype=int)[spatial_order]
        axis.plot(
            x_positions,
            counts,
            color=SCENARIO_COLORS[scenario_name],
            linewidth=0.85,
            marker="o",
            markersize=2.2,
        )
        axis.set_title(scenario_name, loc="left", fontweight="bold")
        axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        axis.set_ylim(bottom=0)
    axis.set_xticks(
        x_positions[::tick_step],
        identifiers[::tick_step],
        rotation=90,
        fontsize=6,
    )
    axes[-1].set_xlabel(
        "RRH identifier (ordered west-to-east; labels thinned for readability)"
    )
    axes[0].set_ylabel("Connectable BBU pools")
    axes[1].set_ylabel("Connectable BBU pools")
    figure.suptitle(
        f"Connectable BBU pools per RRH (K={pool_count})",
        x=0.04,
        ha="left",
        fontweight="bold",
        fontsize=15,
    )
    for axis in axes:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_rrh_count_detail_visualizations(
    rrhs,
    coordinates,
    territories,
    reports_by_scenario,
    output_dir,
):
    output_dir = Path(output_dir)
    map_root = output_dir / "scaled_pool_maps"
    detail_root = output_dir / "detailed_rrh_count"
    paths = []
    map_scenarios = (
        (DISTANCE_ONLY, "nearest_pool"),
        (RRH_COUNT_BALANCED, "rrh_count_balanced"),
    )
    for pool_count in POOL_COUNTS:
        rrh_tables = {
            name: reports_by_scenario[name][pool_count]["rrh_table"]
            for name in SCENARIOS
        }
        pool_tables = {
            name: reports_by_scenario[name][pool_count]["pool_table"]
            for name in SCENARIOS
        }
        paths.append(create_pool_rrh_count_detail(
            pool_tables,
            pool_count,
            territories,
            detail_root / f"rrh_counts_per_bbu_k{pool_count}.png",
        ))
        paths.append(create_rrh_pool_options_detail(
            rrh_tables,
            coordinates,
            pool_count,
            detail_root / f"connectable_bbu_pools_per_rrh_k{pool_count}.png",
        ))
        for scenario_name, scenario_tag in map_scenarios:
            report = reports_by_scenario[scenario_name][pool_count]
            paths.append(create_scaled_pool_map(
                rrhs,
                coordinates,
                report["rrh_table"],
                report["pool_table"],
                territories,
                scenario_name,
                pool_count,
                map_root / scenario_tag / f"bbu_pool_map_k{pool_count}.png",
            ))
    return paths


def run_analysis(
    scenario_path=DEFAULT_INPUT,
    boundary_path=DEFAULT_BOUNDARY,
    output_dir=DEFAULT_OUTPUTS,
    result_dir=DEFAULT_RESULTS,
    balance_weight=150.0,
):
    if balance_weight < 0:
        raise ValueError("Balance weight must be non-negative.")
    rrhs = load_scenario_rrhs(Path(scenario_path))
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:25831", always_xy=True)
    eastings, northings = transformer.transform(
        rrhs["longitude"].to_numpy(),
        rrhs["latitude"].to_numpy(),
    )
    coordinates = np.column_stack((eastings, northings))
    territories = load_territories_from_kml(Path(boundary_path), transformer)
    zone_ids, _ = classify_rrhs_by_territories(coordinates, territories)
    rrh_limits_km = np.asarray(AREA_LIMITS_KM, dtype=float)[zone_ids]
    rrh_limits_m = rrh_limits_km * 1000
    output_root = Path(output_dir)
    result_root = Path(result_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    rrh_tables = []
    pool_tables = []
    loads_by_scenario = {}
    reports_by_scenario = {name: {} for name in SCENARIOS}
    for pool_count in POOL_COUNTS:
        quotas = compute_proportional_quotas(zone_ids, pool_count)
        print(f"Analyzing K={pool_count}, proportional quotas={quotas}...")
        distance_medoids = select_area_constrained_medoids(
            coordinates,
            zone_ids,
            quotas,
            rrh_limits_m,
        )
        balanced_medoids = select_rrh_count_balanced_area_medoids(
            coordinates,
            zone_ids,
            quotas,
            rrh_limits_m,
            balance_weight=balance_weight,
        )
        scenario_reports = {}
        for scenario_name, medoids in (
            (DISTANCE_ONLY, distance_medoids),
            (RRH_COUNT_BALANCED, balanced_medoids),
        ):
            rrh_table, pool_table, _, _, _ = analyze_scenario(
                rrhs,
                coordinates,
                zone_ids,
                territories,
                medoids,
                rrh_limits_km,
                scenario_name,
            )
            rrh_table.insert(0, "pool_count", pool_count)
            pool_table.insert(0, "pool_count", pool_count)
            if scenario_name == DISTANCE_ONLY:
                rrh_table["assigned_bbu_pool"] = rrh_table["nearest_bbu_pool"]
                rrh_table["assigned_bbu_area_id"] = rrh_table["nearest_bbu_area_id"]
                rrh_table["assigned_distance_km"] = rrh_table[
                    "distance_to_nearest_bbu_km"
                ]
                rrh_table["reassigned_for_balance"] = False
                rrh_table["distance_penalty_km"] = 0.0
                rrh_table["cross_area_assigned_link"] = rrh_table["cross_area_link"]
            else:
                assignments, pool_loads = assign_area_rrh_count_balanced_rrhs(
                    rrhs,
                    coordinates,
                    zone_ids,
                    territories,
                    medoids,
                    rrh_limits_m,
                )
                rrh_table, pool_table = attach_assignments(
                    rrh_table,
                    pool_table,
                    assignments,
                    pool_loads,
                )
            if np.any(
                rrh_table["assigned_distance_km"].to_numpy()
                > rrh_limits_km + 1e-9
            ):
                raise ValueError(f"{scenario_name} violates at least one area distance limit.")
            loads = pool_table["assigned_rrh_count"].to_numpy(dtype=int)
            loads_by_scenario[(scenario_name, pool_count)] = loads
            summary_rows.extend(summarize_scenario(
                pool_count,
                scenario_name,
                rrh_table,
                pool_table,
                AREA_LIMITS_KM,
                zone_ids,
                balance_weight,
            ))
            scenario_reports[scenario_name] = (rrh_table, pool_table)
            reports_by_scenario[scenario_name][pool_count] = {
                "rrh_table": rrh_table,
                "pool_table": pool_table,
            }
            rrh_tables.append(rrh_table)
            pool_tables.append(pool_table)
            tag = "nearest_pool" if scenario_name == DISTANCE_ONLY else "rrh_count_balanced"
            rrh_table.to_csv(
                result_root / f"rrh_assignments_{tag}_k{pool_count}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            pool_table.to_csv(
                result_root / f"bbu_rrh_counts_{tag}_k{pool_count}.csv",
                index=False,
                encoding="utf-8-sig",
            )

        before = scenario_reports[DISTANCE_ONLY]
        after = scenario_reports[RRH_COUNT_BALANCED]
        before_metrics = summarize_scenario(
            pool_count, DISTANCE_ONLY, *before, AREA_LIMITS_KM, zone_ids, balance_weight
        )[-1]
        after_metrics = summarize_scenario(
            pool_count,
            RRH_COUNT_BALANCED,
            *after,
            AREA_LIMITS_KM,
            zone_ids,
            balance_weight,
        )[-1]
        print(
            f"  total mean assigned distance "
            f"{before_metrics['mean_assigned_distance_km']:.3f} -> "
            f"{after_metrics['mean_assigned_distance_km']:.3f} km; "
            f"RRH-count std {before_metrics['std_rrhs_per_bbu']:.2f} -> "
            f"{after_metrics['std_rrhs_per_bbu']:.2f}; "
            f"RRH-count range {before_metrics['rrh_count_range']} -> "
            f"{after_metrics['rrh_count_range']}; "
            f"reassigned RRHs="
            f"{after_metrics['rrhs_reassigned_for_rrh_count_balance']}"
        )

    summary = pd.DataFrame(summary_rows)
    rrh_data = pd.concat(rrh_tables, ignore_index=True)
    pool_data = pd.concat(pool_tables, ignore_index=True)
    summary_path = result_root / "area_rrh_count_balance_comparison_summary.csv"
    rrh_data_path = result_root / "rrh_assignments_comparison.csv"
    pool_data_path = result_root / "bbu_rrh_counts_comparison.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    rrh_data.to_csv(rrh_data_path, index=False, encoding="utf-8-sig")
    pool_data.to_csv(pool_data_path, index=False, encoding="utf-8-sig")

    figures = [
        create_rrh_count_distribution_plot(
            loads_by_scenario,
            output_root / "bbu_rrh_count_distribution_before_after.png",
        ),
        create_rrh_count_spread_plot(
            summary,
            output_root / "bbu_rrh_count_variation_before_after.png",
        ),
        create_distance_plot(
            summary,
            output_root / "distance_metrics_rrh_count_balance_before_after.png",
        ),
        create_distance_cdf(
            rrh_data,
            territories,
            output_root / "assigned_distance_cdf_rrh_count_balance_before_after.png",
        ),
    ]
    detailed_figures = create_rrh_count_detail_visualizations(
        rrhs,
        coordinates,
        territories,
        reports_by_scenario,
        output_root,
    )
    print(f"Summary: {summary_path.resolve()}")
    print(f"RRH assignments: {rrh_data_path.resolve()}")
    print(f"RRH counts per pool: {pool_data_path.resolve()}")
    for figure_path in figures:
        print(f"Figure: {figure_path.resolve()}")
    print(f"RRH-count detail maps and plots: {len(detailed_figures)} files")
    print(
        f"Distance limits: {AREA_LIMITS_KM[0]:g} km / {AREA_LIMITS_KM[1]:g} km; "
        f"RRH-count balance weight: {balance_weight:g}"
    )
    return summary, rrh_data, pool_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--balance-weight", type=float, default=150.0)
    args = parser.parse_args()
    run_analysis(
        scenario_path=args.scenario,
        boundary_path=args.boundary,
        output_dir=args.output_dir,
        result_dir=args.result_dir,
        balance_weight=args.balance_weight,
    )


if __name__ == "__main__":
    main()
