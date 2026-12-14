import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer

if __package__:
    from .bbu_average_distance import (
        DEFAULT_BOUNDARY,
        DEFAULT_INPUT,
        POOL_COUNTS,
        allocate_nearest_pools,
        create_map,
        load_scenario_rrhs,
    )
else:
    from bbu_average_distance import (
        DEFAULT_BOUNDARY,
        DEFAULT_INPUT,
        POOL_COUNTS,
        allocate_nearest_pools,
        create_map,
        load_scenario_rrhs,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUTS = PROJECT_ROOT / "bbu_deployment" / "outputs"
DEFAULT_RESULTS = PROJECT_ROOT / "bbu_deployment" / "results"
OPTION_COLORS = ("#2878b5", "#e38b24", "#6f58a8")
CDF_COLORS = ("#2878b5", "#e38b24", "#2a9d68", "#d34e8c", "#7056a8")


def rrh_identifiers(rrhs):
    if "rrh_id" in rrhs.columns:
        identifiers = rrhs["rrh_id"].astype(str).tolist()
    else:
        identifiers = [f"RRH_{index + 1:03d}" for index in range(len(rrhs))]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("RRH identifiers must be unique for connectivity reports.")
    return identifiers


def compact_rrh_identifier(identifier):
    try:
        parsed = json.loads(identifier)
    except (TypeError, ValueError):
        return identifier
    if isinstance(parsed, list) and parsed:
        return str(parsed[0])
    return identifier


def analyze_connectivity_options(
    rrhs,
    coordinates,
    medoids,
    max_distance_km,
):
    coordinates = np.asarray(coordinates, dtype=float)
    medoids = np.asarray(medoids, dtype=int)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) == 0
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("RRH coordinates must be a non-empty finite N-by-2 array.")
    if medoids.ndim != 1 or len(medoids) == 0:
        raise ValueError("At least one BBU medoid is required.")
    if (
        not np.isfinite(max_distance_km)
        or max_distance_km <= 0
    ):
        raise ValueError("Maximum distance must be a positive finite value.")

    identifiers = rrh_identifiers(rrhs)
    pool_ids = [f"BBU_{index + 1:02d}" for index in range(len(medoids))]
    distances_km = (
        np.linalg.norm(
            coordinates[:, np.newaxis, :] - coordinates[medoids][np.newaxis, :, :],
            axis=2,
        )
        / 1000.0
    )
    nearest_indices = np.argmin(distances_km, axis=1)
    connectable = distances_km <= max_distance_km + 1e-12
    option_counts = connectable.sum(axis=1)
    nearest_distances = distances_km[
        np.arange(len(coordinates)),
        nearest_indices,
    ]

    rrh_rows = []
    for rrh_index, rrh_id in enumerate(identifiers):
        options = np.flatnonzero(connectable[rrh_index])
        if option_counts[rrh_index] == 0:
            connection_type = "No BBU within limit"
        elif option_counts[rrh_index] == 1:
            connection_type = "Only feasible BBU"
        else:
            connection_type = "Nearest BBU with alternatives"
        rrh_rows.append({
            "rrh_id": rrh_id,
            "nearest_bbu_pool": pool_ids[nearest_indices[rrh_index]],
            "nearest_distance_km": nearest_distances[rrh_index],
            "connectable_bbu_pools": json.dumps(
                [pool_ids[index] for index in options]
            ),
            "connectable_distances_km": json.dumps({
                pool_ids[index]: round(float(distances_km[rrh_index, index]), 4)
                for index in options
            }),
            "num_connectable_bbu_pools": int(option_counts[rrh_index]),
            "connection_type": connection_type,
        })

    pool_rows = []
    for pool_index, pool_id in enumerate(pool_ids):
        only_option_mask = (option_counts == 1) & connectable[:, pool_index]
        nearest_with_alternatives_mask = (
            (option_counts > 1) & (nearest_indices == pool_index)
        )
        connectable_not_nearest_mask = (
            connectable[:, pool_index] & (nearest_indices != pool_index)
        )
        only_ids = [
            identifiers[index]
            for index in np.flatnonzero(only_option_mask)
        ]
        nearest_ids = [
            identifiers[index]
            for index in np.flatnonzero(nearest_with_alternatives_mask)
        ]
        alternative_ids = [
            identifiers[index]
            for index in np.flatnonzero(connectable_not_nearest_mask)
        ]
        pool_rows.append({
            "bbu_pool": pool_id,
            "easting_m": float(coordinates[medoids[pool_index], 0]),
            "northing_m": float(coordinates[medoids[pool_index], 1]),
            "rrhs_only_feasible_option_count": len(only_ids),
            "rrhs_only_feasible_option": json.dumps(only_ids),
            "rrhs_nearest_with_alternatives_count": len(nearest_ids),
            "rrhs_nearest_with_alternatives": json.dumps(nearest_ids),
            "other_connectable_rrhs_count": len(alternative_ids),
            "other_connectable_rrhs": json.dumps(alternative_ids),
        })

    return pd.DataFrame(pool_rows), pd.DataFrame(rrh_rows)


def create_pool_option_chart(pool_table, output_path, max_distance_km, title):
    pool_count = len(pool_table)
    positions = np.arange(pool_count)
    width = 0.26
    categories = (
        (
            "rrhs_only_feasible_option_count",
            "Only feasible option",
        ),
        (
            "rrhs_nearest_with_alternatives_count",
            "Nearest, alternatives available",
        ),
        (
            "other_connectable_rrhs_count",
            "Connectable, not nearest",
        ),
    )

    figure_width = max(13, pool_count * 0.38)
    figure, axis = plt.subplots(
        figsize=(figure_width, 7),
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    for category_index, (column, label) in enumerate(categories):
        axis.bar(
            positions + (category_index - 1) * width,
            pool_table[column].to_numpy(),
            width,
            color=OPTION_COLORS[category_index],
            label=label,
        )

    axis.set_xticks(positions, pool_table["bbu_pool"], rotation=55, ha="right")
    axis.set_xlabel("BBU pool")
    axis.set_ylabel("Number of RRHs")
    axis.set_title(
        f"{title}\nConnection options counted within ≤ {max_distance_km:g} km",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", frameon=True, facecolor="white")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_rrh_option_chart(
    rrh_table,
    coordinates,
    output_path,
    max_distance_km,
    title,
):
    spatial_order = np.lexsort((coordinates[:, 1], coordinates[:, 0]))
    x_positions = np.arange(len(spatial_order))
    option_counts = rrh_table["num_connectable_bbu_pools"].to_numpy()[
        spatial_order
    ]
    identifiers = np.asarray([
        compact_rrh_identifier(identifier)
        for identifier in rrh_table["rrh_id"].astype(str)
    ])[spatial_order]
    tick_step = max(1, int(np.ceil(len(identifiers) / 35)))
    tick_positions = x_positions[::tick_step]

    figure, axis = plt.subplots(figsize=(24, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    axis.plot(
        x_positions,
        option_counts,
        color="#2878b5",
        linewidth=0.7,
        alpha=0.7,
        zorder=1,
    )
    axis.scatter(
        x_positions,
        option_counts,
        color="#2878b5",
        s=9,
        zorder=2,
    )
    axis.set_xticks(
        tick_positions,
        identifiers[::tick_step],
        rotation=90,
        fontsize=6,
    )
    axis.set_xlabel(
        "RRH identifier (ordered west-to-east, then south-to-north; "
        "labels thinned for readability)"
    )
    axis.set_ylabel("Number of connectable BBU pools")
    axis.set_title(
        f"{title}\nConnection options counted within ≤ {max_distance_km:g} km",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.set_axisbelow(True)
    axis.set_ylim(bottom=0)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def save_option_reports(
    pool_table,
    rrh_table,
    result_dir,
    placement_name,
    pool_count,
    max_distance_km,
):
    placement_dir = result_dir / f"connectivity_{placement_name}"
    placement_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"k{pool_count}_max{max_distance_km:g}km"
    pool_path = placement_dir / f"bbu_rrh_options_{suffix}.csv"
    rrh_path = placement_dir / f"rrh_connectable_bbus_{suffix}.csv"
    pool_table.to_csv(pool_path, index=False, encoding="utf-8-sig")
    rrh_table.to_csv(rrh_path, index=False, encoding="utf-8-sig")
    return pool_path, rrh_path


def create_load_chart(pool_table, output_path, max_distance_km):
    pool_table = pool_table.sort_values("bbu_pool")
    figure, axis = plt.subplots(
        figsize=(max(12, len(pool_table) * 0.32), 6),
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    counts = pool_table["assigned_rrh_count"].to_numpy()
    positions = np.arange(len(pool_table))
    axis.bar(positions, counts, color="#2878b5", width=0.8)
    axis.axhline(
        counts.mean(),
        color="#d34e8c",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean load: {counts.mean():.1f} RRHs",
    )
    axis.set_xticks(positions, pool_table["bbu_pool"], rotation=55, ha="right")
    axis.set_xlabel("BBU pool")
    axis.set_ylabel("RRHs assigned to nearest BBU")
    axis.set_title(
        f"RRH distribution across BBU pools (≤ {max_distance_km:g} km)",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", frameon=True, facecolor="white")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_distance_comparison_cdf(
    baseline_distances,
    limited_distances,
    max_distance_km,
    output_path,
):
    figure, axis = plt.subplots(figsize=(12, 8), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    legend_handles = []
    pool_counts = sorted(set(baseline_distances) & set(limited_distances))

    for index, pool_count in enumerate(pool_counts):
        color = CDF_COLORS[index % len(CDF_COLORS)]
        for series, linestyle, label in (
            (baseline_distances[pool_count], "-", "no limit"),
            (limited_distances[pool_count], "--", f"≤ {max_distance_km:g} km"),
        ):
            sorted_distances = np.sort(np.asarray(series, dtype=float))
            cumulative = (
                np.arange(1, len(sorted_distances) + 1)
                / len(sorted_distances)
            )
            axis.step(
                sorted_distances,
                cumulative,
                where="post",
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
            )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2,
                label=f"{pool_count} pools",
            )
        )

    legend_handles.extend([
        Line2D([0], [0], color="#333333", linestyle="-", label="No distance limit"),
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            label=f"Hard limit: {max_distance_km:g} km",
        ),
    ])
    axis.axvline(
        max_distance_km,
        color="#555555",
        linestyle=":",
        linewidth=1.2,
    )
    axis.set_xlabel("Distance to nearest BBU pool (km)")
    axis.set_ylabel("Cumulative proportion of RRHs")
    axis.set_ylim(0, 1.02)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        ncol=2,
    )
    axis.set_title(
        "Nearest-BBU distance CDF: unconstrained vs distance-limited",
        loc="left",
        fontweight="bold",
    )
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_evolution_charts(
    summary_table,
    baseline_loads_by_k,
    limited_loads_by_k,
    output_dir,
    max_distance_km,
):
    feasible = summary_table[summary_table["feasible"]].sort_values("pool_count")
    if feasible.empty:
        raise ValueError("No feasible pool counts are available for comparison.")
    pool_counts = feasible["pool_count"].to_numpy()
    total_rrhs = int(
        feasible.iloc[0][[
            "baseline_rrhs_with_no_options",
            "baseline_rrhs_with_one_option",
            "baseline_rrhs_with_multiple_options",
        ]].sum()
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    metric_panels = (
        (
            axes[0, 0],
            "Mean nearest-BBU distance",
            "baseline_mean_distance_km",
            "mean_distance_km",
            "Mean distance (km)",
        ),
        (
            axes[0, 1],
            "95th percentile nearest-BBU distance",
            "baseline_p95_distance_km",
            "p95_distance_km",
            "Distance (km)",
        ),
        (
            axes[1, 0],
            "Maximum RRHs assigned to one BBU",
            "baseline_max_rrhs_per_bbu",
            "max_rrhs_per_bbu",
            "RRHs per BBU",
        ),
        (
            axes[1, 1],
            "Load standard deviation across BBUs",
            "baseline_std_rrhs_per_bbu",
            "std_rrhs_per_bbu",
            "RRHs per BBU",
        ),
    )
    for axis, title, baseline_column, limited_column, ylabel in metric_panels:
        axis.plot(
            pool_counts,
            feasible[baseline_column],
            color="#2878b5",
            marker="o",
            linewidth=2,
            label="Before: no limit",
        )
        axis.plot(
            pool_counts,
            feasible[limited_column],
            color="#e38b24",
            marker="o",
            linewidth=2,
            label=f"After: ≤ {max_distance_km:g} km",
        )
        if baseline_column == "baseline_p95_distance_km":
            axis.axhline(
                max_distance_km,
                color="#555555",
                linestyle=":",
                linewidth=1.2,
                label=f"{max_distance_km:g} km limit",
            )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Number of BBU pools")
        axis.set_ylabel(ylabel)
        axis.set_xticks(pool_counts)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        axis.legend(frameon=True, facecolor="white", fontsize=8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    distance_path = Path(output_dir) / "distance_and_load_evolution.png"
    distance_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(distance_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)

    positions = np.arange(len(pool_counts))
    bar_width = 0.36
    category_specs = (
        ("No BBU within limit", "baseline_rrhs_with_no_options",
         "rrhs_with_no_options", "#c44536"),
        ("Only one BBU option", "baseline_rrhs_with_one_option",
         "rrhs_with_one_option", "#e9a23b"),
        ("Multiple BBU options", "baseline_rrhs_with_multiple_options",
         "rrhs_with_multiple_options", "#2a9d68"),
    )
    figure, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    for placement_offset, placement, label in (
        (-bar_width / 2, "baseline", "Before: no limit"),
        (bar_width / 2, "limited", f"After: ≤ {max_distance_km:g} km"),
    ):
        bottoms = np.zeros(len(feasible), dtype=float)
        for category_label, baseline_col, limited_col, color in category_specs:
            column = baseline_col if placement == "baseline" else limited_col
            values = feasible[column].to_numpy()
            axis.bar(
                positions + placement_offset,
                values,
                width=bar_width,
                bottom=bottoms,
                color=color,
                label=category_label if placement == "baseline" else None,
                edgecolor="white",
                linewidth=0.35,
            )
            bottoms += values

    axis.set_xticks(positions, [str(value) for value in pool_counts])
    axis.set_xlabel("Number of BBU pools")
    axis.set_ylabel(f"Number of RRHs ({total_rrhs:,} total)")
    axis.set_title(
        "Connection options by K (paired bars: left = before, right = after)",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.set_axisbelow(True)
    category_legend = [
        Patch(facecolor=color, label=category_label)
        for category_label, _, _, color in category_specs
    ]
    axis.legend(
        handles=category_legend,
        loc="upper right",
        ncol=1,
        frameon=True,
        facecolor="white",
        fontsize=8,
    )
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    options_path = Path(output_dir) / "connectivity_availability_evolution.png"
    figure.savefig(options_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)

    box_data = []
    box_positions = []
    box_colors = []
    for index, pool_count in enumerate(pool_counts):
        box_data.extend([
            baseline_loads_by_k[pool_count],
            limited_loads_by_k[pool_count],
        ])
        box_positions.extend([index * 2 + 1, index * 2 + 2])
        box_colors.extend(["#2878b5", "#e38b24"])

    figure, axis = plt.subplots(figsize=(13, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    boxplot = axis.boxplot(
        box_data,
        positions=box_positions,
        widths=0.72,
        patch_artist=True,
        showmeans=True,
        showfliers=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#333333",
            "markersize": 4,
        },
        medianprops={"color": "#222222", "linewidth": 1.4},
    )
    for patch, color in zip(boxplot["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.68)
    axis.set_xticks(
        [index * 2 + 1.5 for index in range(len(pool_counts))],
        [str(value) for value in pool_counts],
    )
    axis.set_xlabel("Number of BBU pools")
    axis.set_ylabel("RRHs assigned per BBU")
    axis.set_title(
        "Distribution of RRHs per BBU before and after the distance limit",
        loc="left",
        fontweight="bold",
    )
    axis.legend(
        handles=[
            Patch(facecolor="#2878b5", alpha=0.68, label="Before: no limit"),
            Patch(
                facecolor="#e38b24",
                alpha=0.68,
                label=f"After: ≤ {max_distance_km:g} km",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor="#333333",
                label="Mean",
            ),
        ],
        loc="upper right",
        frameon=True,
        facecolor="white",
    )
    axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    load_path = Path(output_dir) / "bbu_load_distribution_evolution.png"
    figure.savefig(load_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return distance_path, options_path, load_path


def run_analysis(
    scenario_path=DEFAULT_INPUT,
    boundary_path=DEFAULT_BOUNDARY,
    max_distance_km=4.0,
    output_dir=DEFAULT_OUTPUTS,
    result_dir=DEFAULT_RESULTS,
):
    if not np.isfinite(max_distance_km) or max_distance_km <= 0:
        raise ValueError("Maximum distance must be a positive finite value.")

    rrhs = load_scenario_rrhs(scenario_path)
    identifiers = rrh_identifiers(rrhs)
    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:25831",
        always_xy=True,
    )
    eastings, northings = transformer.transform(
        rrhs["longitude"].to_numpy(),
        rrhs["latitude"].to_numpy(),
    )
    coordinates = np.column_stack((eastings, northings))
    limit_m = max_distance_km * 1000
    output_root = Path(output_dir) / f"distance_limit_{max_distance_km:g}km"
    result_root = Path(result_dir) / f"distance_limit_{max_distance_km:g}km"
    baseline_output = output_root / "baseline_connectivity"
    limited_output = output_root / "limited_connectivity"
    baseline_maps = output_root / "baseline_placements"
    limited_maps = output_root / "limited_placements"
    result_root.mkdir(parents=True, exist_ok=True)

    baseline_distances = {}
    limited_distances = {}
    baseline_loads_by_k = {}
    limited_loads_by_k = {}
    summary_rows = []
    errors = []

    for pool_count in POOL_COUNTS:
        print(f"Analyzing K={pool_count}...")
        baseline_medoids, baseline_assignments, baseline_nearest = (
            allocate_nearest_pools(coordinates, pool_count)
        )
        baseline_distances[pool_count] = baseline_nearest / 1000

        baseline_pools, baseline_rrhs = analyze_connectivity_options(
            rrhs,
            coordinates,
            baseline_medoids,
            max_distance_km,
        )
        baseline_loads = np.bincount(
            baseline_assignments,
            minlength=pool_count,
        )
        baseline_loads_by_k[pool_count] = baseline_loads
        baseline_pools["assigned_rrh_count"] = baseline_loads
        baseline_option_counts = baseline_rrhs[
            "num_connectable_bbu_pools"
        ]
        baseline_summary = {
            "baseline_mean_distance_km": float(
                baseline_nearest.mean() / 1000
            ),
            "baseline_max_distance_km": float(
                baseline_nearest.max() / 1000
            ),
            "baseline_p95_distance_km": float(
                np.percentile(baseline_nearest, 95) / 1000
            ),
            "baseline_rrhs_with_one_option": int(
                (baseline_option_counts == 1).sum()
            ),
            "baseline_rrhs_with_multiple_options": int(
                (baseline_option_counts > 1).sum()
            ),
            "baseline_rrhs_with_no_options": int(
                (baseline_option_counts == 0).sum()
            ),
            "baseline_mean_rrhs_per_bbu": float(baseline_loads.mean()),
            "baseline_min_rrhs_per_bbu": int(baseline_loads.min()),
            "baseline_max_rrhs_per_bbu": int(baseline_loads.max()),
            "baseline_std_rrhs_per_bbu": float(baseline_loads.std()),
        }
        save_option_reports(
            baseline_pools,
            baseline_rrhs,
            result_root,
            "baseline",
            pool_count,
            max_distance_km,
        )
        create_pool_option_chart(
            baseline_pools,
            baseline_output / f"bbu_options_k{pool_count}.png",
            max_distance_km,
            (
                f"Baseline: mean-distance placement, no hard "
                f"{max_distance_km:g} km limit (K={pool_count})"
            ),
        )
        create_rrh_option_chart(
            baseline_rrhs,
            coordinates,
            baseline_output / f"rrh_options_k{pool_count}.png",
            max_distance_km,
            (
                f"Baseline: mean-distance placement, no hard "
                f"{max_distance_km:g} km limit (K={pool_count})"
            ),
        )
        baseline_map_path = (
            baseline_maps
            / f"bbu_average_distance_k{pool_count}_baseline.png"
        )
        create_map(
            rrhs,
            coordinates,
            baseline_medoids,
            baseline_assignments,
            boundary_path,
            baseline_map_path,
        )

        try:
            limited_medoids, limited_assignments, nearest_distances = (
                allocate_nearest_pools(
                    coordinates,
                    pool_count,
                    max_distance_m=limit_m,
                )
            )
        except ValueError as error:
            errors.append((pool_count, str(error)))
            summary_rows.append({
                "pool_count": pool_count,
                "max_distance_km": max_distance_km,
                **baseline_summary,
                "baseline_pool_locations_map": str(baseline_map_path),
                "feasible": False,
                "error": str(error),
            })
            print(f"K={pool_count} is infeasible: {error}")
            continue

        limited_distances[pool_count] = nearest_distances / 1000
        limited_pools, limited_rrh_options = analyze_connectivity_options(
            rrhs,
            coordinates,
            limited_medoids,
            max_distance_km,
        )
        limited_loads = np.bincount(
            limited_assignments,
            minlength=pool_count,
        )
        limited_loads_by_k[pool_count] = limited_loads
        limited_pools["assigned_rrh_count"] = limited_loads

        save_option_reports(
            limited_pools,
            limited_rrh_options,
            result_root,
            "limited",
            pool_count,
            max_distance_km,
        )
        create_pool_option_chart(
            limited_pools,
            limited_output / f"bbu_options_k{pool_count}.png",
            max_distance_km,
            (
                f"Constrained re-optimization: all RRHs within "
                f"{max_distance_km:g} km (K={pool_count})"
            ),
        )
        create_rrh_option_chart(
            limited_rrh_options,
            coordinates,
            limited_output / f"rrh_options_k{pool_count}.png",
            max_distance_km,
            (
                f"Constrained re-optimization: all RRHs within "
                f"{max_distance_km:g} km (K={pool_count})"
            ),
        )

        suffix = f"k{pool_count}_max{max_distance_km:g}km"
        map_path = limited_maps / f"bbu_average_distance_{suffix}.png"
        mean_distance_km = create_map(
            rrhs,
            coordinates,
            limited_medoids,
            limited_assignments,
            boundary_path,
            map_path,
            max_distance_km=max_distance_km,
        )
        load_path = limited_maps / f"bbu_rrh_load_{suffix}.png"
        create_load_chart(limited_pools, load_path, max_distance_km)

        assignments_table = pd.DataFrame({
            "rrh_id": identifiers,
            "bbu_pool": [
                f"BBU_{index + 1:02d}" for index in limited_assignments
            ],
            "distance_to_bbu_km": nearest_distances / 1000,
        })
        assignments_table.to_csv(
            result_root / f"rrh_bbu_assignments_{suffix}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pool_locations = rrhs.iloc[limited_medoids].copy().reset_index(drop=True)
        pool_locations["bbu_pool"] = [
            f"BBU_{index + 1:02d}" for index in range(pool_count)
        ]
        pool_locations["easting_m"] = coordinates[limited_medoids, 0]
        pool_locations["northing_m"] = coordinates[limited_medoids, 1]
        pool_locations["assigned_rrh_count"] = limited_loads
        pool_locations.to_csv(
            result_root / f"bbu_pool_locations_{suffix}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        option_counts = limited_rrh_options["num_connectable_bbu_pools"]
        summary_rows.append({
            "pool_count": pool_count,
            "max_distance_km": max_distance_km,
            **baseline_summary,
            "feasible": True,
            "baseline_pool_locations_map": str(baseline_map_path),
            "uncovered_rrhs": int(np.sum(nearest_distances > limit_m)),
            "mean_distance_km": mean_distance_km,
            "median_distance_km": float(np.median(nearest_distances) / 1000),
            "p95_distance_km": float(np.percentile(nearest_distances, 95) / 1000),
            "max_distance_observed_km": float(nearest_distances.max() / 1000),
            "min_rrhs_per_bbu": int(limited_loads.min()),
            "mean_rrhs_per_bbu": float(limited_loads.mean()),
            "max_rrhs_per_bbu": int(limited_loads.max()),
            "std_rrhs_per_bbu": float(limited_loads.std()),
            "rrhs_with_one_option": int((option_counts == 1).sum()),
            "rrhs_with_multiple_options": int((option_counts > 1).sum()),
            "rrhs_with_no_options": int((option_counts == 0).sum()),
            "pool_locations_map": str(map_path),
            "pool_load_figure": str(load_path),
        })
        print(
            f"K={pool_count}: mean={mean_distance_km:.3f} km, "
            f"max={nearest_distances.max() / 1000:.3f} km, "
            f"load min/mean/max={limited_loads.min()}/"
            f"{limited_loads.mean():.1f}/{limited_loads.max()}, "
            f"RRHs with one/multiple options="
            f"{(option_counts == 1).sum()}/{(option_counts > 1).sum()}"
        )

    summary_table = pd.DataFrame(summary_rows)
    summary_path = result_root / "distance_limit_summary.csv"
    summary_table.to_csv(summary_path, index=False, encoding="utf-8-sig")
    evolution_paths = create_evolution_charts(
        summary_table,
        baseline_loads_by_k,
        limited_loads_by_k,
        output_root,
        max_distance_km,
    )
    print("Evolution figures:")
    for path in evolution_paths:
        print(f" - {path.resolve()}")
    if limited_distances:
        cdf_path = output_root / "nearest_distance_cdf_comparison.png"
        create_distance_comparison_cdf(
            baseline_distances,
            limited_distances,
            max_distance_km,
            cdf_path,
        )
        limited_distance_table = pd.DataFrame({"rrh_id": identifiers})
        for pool_count, distances in sorted(limited_distances.items()):
            limited_distance_table[f"distance_k{pool_count}_km"] = distances
        limited_distance_table.to_csv(
            result_root / "nearest_bbu_distances_limited.csv",
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Distance CDF comparison: {cdf_path.resolve()}")
    print(f"Distance-limit summary: {summary_path.resolve()}")
    if errors:
        print("Some pool counts could not satisfy the requested limit:")
        for pool_count, error in errors:
            print(f" - K={pool_count}: {error}")
    return summary_table


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze RRH connectivity options and re-optimize BBU medoids "
            "under a hard maximum distance."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument(
        "--max-distance-km",
        type=float,
        default=4.0,
        help=(
            "Maximum RRH-to-nearest-BBU distance in km; default is 4 km. "
            "This limit is used for option counts and constrained placement."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    try:
        run_analysis(
            scenario_path=args.scenario,
            boundary_path=args.boundary,
            max_distance_km=args.max_distance_km,
            output_dir=args.output_dir,
            result_dir=args.result_dir,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
