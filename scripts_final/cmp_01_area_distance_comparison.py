#!/usr/bin/env python3
"""Compare global 4 km BBU placement with proportional two-area placement."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

if __package__:
    from .util_bbu_average_distance import (
        DEFAULT_INPUT,
        POOL_COUNTS,
        allocate_nearest_pools,
        load_scenario_rrhs,
        pairwise_distances,
        pool_colors,
    )
    from .alg_01_distance_delay_kmedian import (
        _run_distance_swap,
        classify_rrhs_by_territories,
        compute_proportional_quotas,
        k_medoids_kmedian_zoned,
        load_territories_from_kml,
    )
else:
    from util_bbu_average_distance import (
        DEFAULT_INPUT,
        POOL_COUNTS,
        allocate_nearest_pools,
        load_scenario_rrhs,
        pairwise_distances,
        pool_colors,
    )
    from alg_01_distance_delay_kmedian import (
        _run_distance_swap,
        classify_rrhs_by_territories,
        compute_proportional_quotas,
        k_medoids_kmedian_zoned,
        load_territories_from_kml,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS = PROJECT_ROOT / "scripts_final" / "outputs" / "area_distance_comparison"
DEFAULT_RESULTS = PROJECT_ROOT / "scripts_final" / "results" / "area_distance_comparison"
DEFAULT_BOUNDARY = PROJECT_ROOT / "_shared" / "data" / "input" / "separated_area.kml"
GLOBAL_LIMIT_KM = 4.0
AREA_LIMITS_KM = (2.0, 5.0)
CDF_COLORS = ("#2878b5", "#e38b24", "#2a9d68", "#d34e8c", "#7056a8")
AREA_COLORS = ("#c44536", "#2878b5")
OPTION_COLORS = ("#2878b5", "#e38b24", "#6f58a8")


def _milp_feasible_medoids(
    distances,
    zone_ids,
    quotas,
    max_dist_per_rrh_m,
):
    coverage = distances <= max_dist_per_rrh_m[:, np.newaxis] + 1e-9
    zone_membership = np.vstack([
        zone_ids == zone_index for zone_index in range(len(quotas))
    ]).astype(float)
    constraints = vstack(
        (csr_matrix(coverage.astype(float)), csr_matrix(zone_membership)),
        format="csr",
    )
    lower_bounds = np.concatenate((
        np.ones(len(zone_ids)),
        np.asarray(quotas, dtype=float),
    ))
    upper_bounds = np.concatenate((
        np.full(len(zone_ids), np.inf),
        np.asarray(quotas, dtype=float),
    ))
    result = milp(
        c=np.zeros(len(zone_ids)),
        integrality=np.ones(len(zone_ids)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            constraints,
            lower_bounds,
            upper_bounds,
        ),
        options={"time_limit": 120},
    )
    if result.x is None:
        raise ValueError(
            "The exact proportional quotas cannot cover all RRHs under "
            f"the requested area limits: {result.message}"
        )
    selected = np.flatnonzero(result.x > 0.5)
    if (
        len(selected) != sum(quotas)
        or not coverage[:, selected].any(axis=1).all()
        or not np.array_equal(
            np.bincount(zone_ids[selected], minlength=len(quotas)),
            quotas,
        )
    ):
        raise ValueError(
            "The area-constrained placement solver returned a solution "
            "that does not satisfy coverage and exact quota constraints."
        )
    return selected


def select_area_constrained_medoids(
    coordinates,
    zone_ids,
    quotas,
    max_dist_per_rrh_m,
):
    try:
        selected = np.asarray(
            k_medoids_kmedian_zoned(
                X=coordinates,
                zone_ids=zone_ids,
                zone_quotas=quotas,
                max_dist_per_rrh_m=max_dist_per_rrh_m,
                assignment_mode="nearest",
                balance_weight=0.0,
            ),
            dtype=int,
        )
    except ValueError:
        distances = pairwise_distances(coordinates)
        selected = _milp_feasible_medoids(
            distances,
            zone_ids,
            quotas,
            max_dist_per_rrh_m,
        )
        selected = _run_distance_swap(
            distances,
            selected,
            zone_ids,
            max_iter=100,
            max_dist_per_rrh_m=max_dist_per_rrh_m,
        )

    nearest_distances = np.min(
        pairwise_distances(coordinates)[:, selected],
        axis=1,
    )
    if np.any(nearest_distances > max_dist_per_rrh_m + 1e-6):
        raise ValueError("Area-constrained placement leaves RRHs over their limits.")
    if not np.array_equal(
        np.bincount(zone_ids[selected], minlength=len(quotas)),
        quotas,
    ):
        raise ValueError("Area-constrained placement did not preserve proportional quotas.")
    return selected


def analyze_scenario(
    rrhs,
    coordinates,
    zone_ids,
    territories,
    medoids,
    rrh_limits_km,
    scenario_name,
):
    medoids = np.asarray(medoids, dtype=int)
    medoid_order = sorted(
        range(len(medoids)),
        key=lambda index: (
            int(zone_ids[medoids[index]]),
            str(rrhs.iloc[medoids[index]]["rrh_id"]),
        ),
    )
    medoids = medoids[medoid_order]
    pool_zone_ids = zone_ids[medoids]
    pool_ids = [f"BBU_{index + 1:02d}" for index in range(len(medoids))]
    distances_km = (
        np.linalg.norm(
            coordinates[:, np.newaxis, :] - coordinates[medoids][np.newaxis, :, :],
            axis=2,
        )
        / 1000
    )
    connectable = distances_km <= rrh_limits_km[:, np.newaxis] + 1e-12
    option_counts = connectable.sum(axis=1)
    nearest_indices = np.argmin(distances_km, axis=1)
    nearest_distances = distances_km[
        np.arange(len(coordinates)),
        nearest_indices,
    ]

    rrh_rows = []
    identifiers = rrhs["rrh_id"].astype(str).to_numpy()
    for rrh_index, rrh_id in enumerate(identifiers):
        options = np.flatnonzero(connectable[rrh_index])
        if len(options) == 0:
            category = "No feasible BBU"
        elif len(options) == 1:
            category = "Only feasible BBU"
        else:
            category = "Nearest BBU with alternatives"
        rrh_rows.append({
            "scenario": scenario_name,
            "rrh_id": rrh_id,
            "rrh_area_id": int(zone_ids[rrh_index] + 1),
            "rrh_area": territories[zone_ids[rrh_index]]["name"],
            "distance_limit_km": float(rrh_limits_km[rrh_index]),
            "nearest_bbu_pool": pool_ids[nearest_indices[rrh_index]],
            "nearest_bbu_area_id": int(pool_zone_ids[nearest_indices[rrh_index]] + 1),
            "nearest_bbu_area": territories[
                pool_zone_ids[nearest_indices[rrh_index]]
            ]["name"],
            "distance_to_nearest_bbu_km": float(nearest_distances[rrh_index]),
            "cross_area_link": bool(
                zone_ids[rrh_index] != pool_zone_ids[nearest_indices[rrh_index]]
            ),
            "num_connectable_bbu_pools": int(option_counts[rrh_index]),
            "connection_category": category,
            "connectable_bbu_pools": json.dumps([
                pool_ids[index] for index in options
            ]),
            "connectable_distances_km": json.dumps({
                pool_ids[index]: round(float(distances_km[rrh_index, index]), 4)
                for index in options
            }),
        })
    rrh_table = pd.DataFrame(rrh_rows)

    pool_rows = []
    loads = np.bincount(nearest_indices, minlength=len(medoids))
    for pool_index, medoid_index in enumerate(medoids):
        only_option = np.flatnonzero(
            (option_counts == 1) & connectable[:, pool_index]
        )
        nearest_with_alternatives = np.flatnonzero(
            (option_counts > 1) & (nearest_indices == pool_index)
        )
        other_connectable = np.flatnonzero(
            connectable[:, pool_index] & (nearest_indices != pool_index)
        )
        pool_rows.append({
            "scenario": scenario_name,
            "bbu_pool": pool_ids[pool_index],
            "bbu_area_id": int(pool_zone_ids[pool_index] + 1),
            "bbu_area": territories[pool_zone_ids[pool_index]]["name"],
            "site_id": rrhs.iloc[medoid_index].get("site_id", ""),
            "latitude": float(rrhs.iloc[medoid_index]["latitude"]),
            "longitude": float(rrhs.iloc[medoid_index]["longitude"]),
            "easting_m": float(coordinates[medoid_index, 0]),
            "northing_m": float(coordinates[medoid_index, 1]),
            "assigned_rrh_count": int(loads[pool_index]),
            "rrhs_only_feasible_option_count": int(len(only_option)),
            "rrhs_only_feasible_option": json.dumps(
                identifiers[only_option].tolist()
            ),
            "rrhs_nearest_with_alternatives_count": int(
                len(nearest_with_alternatives)
            ),
            "rrhs_nearest_with_alternatives": json.dumps(
                identifiers[nearest_with_alternatives].tolist()
            ),
            "other_connectable_rrhs_count": int(len(other_connectable)),
            "other_connectable_rrhs": json.dumps(
                identifiers[other_connectable].tolist()
            ),
        })
    pool_table = pd.DataFrame(pool_rows)

    rrh_indices = np.repeat(np.arange(len(rrhs)), len(medoids))
    pool_indices = np.tile(np.arange(len(medoids)), len(rrhs))
    pair_table = pd.DataFrame({
        "scenario": scenario_name,
        "rrh_id": identifiers[rrh_indices],
        "rrh_area_id": zone_ids[rrh_indices] + 1,
        "rrh_area": [
            territories[index]["name"] for index in zone_ids[rrh_indices]
        ],
        "bbu_pool": np.asarray(pool_ids)[pool_indices],
        "bbu_area_id": pool_zone_ids[pool_indices] + 1,
        "bbu_area": [
            territories[index]["name"] for index in pool_zone_ids[pool_indices]
        ],
        "distance_km": distances_km[rrh_indices, pool_indices],
        "within_rrh_area_limit": connectable[rrh_indices, pool_indices],
        "is_nearest_bbu": (
            pool_indices == np.repeat(nearest_indices, len(medoids))
        ),
    })
    return rrh_table, pool_table, pair_table, distances_km, pool_zone_ids


def create_area_split_cdf(
    nearest_data,
    area_counts,
    territories,
    output_path,
):
    """Plot nearest-BBU distance CDFs for the proportional two-area split only."""
    area_shares = area_counts / area_counts.sum() * 100
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(19, 6),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    panel_specs = (("Area 1", 1), ("Area 2", 2), ("All RRHs", 0))

    for axis, (panel_name, area_id) in zip(axes, panel_specs):
        if area_id:
            area_index = area_id - 1
            title = (
                f"{panel_name}: {territories[area_index]['name']}\n"
                f"{area_counts[area_index]:,} RRHs ({area_shares[area_index]:.1f}%)"
            )
        else:
            title = f"{panel_name}: {int(area_counts.sum()):,} RRHs"

        for color_index, pool_count in enumerate(POOL_COUNTS):
            selected = (
                (nearest_data["pool_count"] == pool_count)
                & (nearest_data["scenario"] == "Area split, 2/5 km")
            )
            if area_id:
                selected &= nearest_data["rrh_area_id"] == area_id
            values = np.sort(
                nearest_data.loc[
                    selected,
                    "distance_to_nearest_bbu_km",
                ].to_numpy(dtype=float)
            )
            cumulative = np.arange(1, len(values) + 1) / len(values)
            axis.step(
                values,
                cumulative,
                where="post",
                color=CDF_COLORS[color_index],
                linestyle="-",
                linewidth=1.8,
                label=f"K={pool_count}",
            )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Distance to nearest BBU pool (km)")
        axis.set_ylim(0, 1.02)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    axes[0].set_ylabel("Cumulative proportion of RRHs")
    axes[0].legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        facecolor="white",
        fontsize=8,
    )
    figure.suptitle(
        "Nearest-BBU distance CDF: proportional area split (2 km / 5 km)",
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


def create_comparison_cdf(
    nearest_data,
    area_counts,
    territories,
    output_path,
):
    area_shares = area_counts / area_counts.sum() * 100
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(19, 6),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    panel_specs = (("Area 1", 1), ("Area 2", 2), ("All RRHs", 0))
    scenario_styles = {
        "Global, 4 km": "-",
        "Area split, 2/5 km": "--",
    }

    for axis, (panel_name, area_id) in zip(axes, panel_specs):
        if area_id:
            area_index = area_id - 1
            title = (
                f"{panel_name}: {territories[area_index]['name']}\n"
                f"{area_counts[area_index]:,} RRHs ({area_shares[area_index]:.1f}%)"
            )
        else:
            title = f"{panel_name}: {int(area_counts.sum()):,} RRHs"

        for color_index, pool_count in enumerate(POOL_COUNTS):
            for scenario_name, linestyle in scenario_styles.items():
                selected = (
                    (nearest_data["pool_count"] == pool_count)
                    & (nearest_data["scenario"] == scenario_name)
                )
                if area_id:
                    selected &= nearest_data["rrh_area_id"] == area_id
                values = np.sort(
                    nearest_data.loc[
                        selected,
                        "distance_to_nearest_bbu_km",
                    ].to_numpy(dtype=float)
                )
                cumulative = np.arange(1, len(values) + 1) / len(values)
                axis.step(
                    values,
                    cumulative,
                    where="post",
                    color=CDF_COLORS[color_index],
                    linestyle=linestyle,
                    linewidth=1.8,
                )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Distance to nearest BBU pool (km)")
        axis.set_ylim(0, 1.02)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    axes[0].set_ylabel("Cumulative proportion of RRHs")
    pool_legend_handles = [
        Line2D([0], [0], color=color, linewidth=2, label=f"K={pool_count}")
        for pool_count, color in zip(POOL_COUNTS, CDF_COLORS)
    ]
    scenario_legend_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="-",
            label="Global placement (4 km)",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            label="Area split (2 km / 5 km)",
        ),
    ]
    axes[0].legend(
        handles=pool_legend_handles,
        loc="upper left",
        ncol=1,
        frameon=True,
        facecolor="white",
        fontsize=8,
    )
    axes[2].legend(
        handles=scenario_legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        fontsize=8,
    )
    figure.suptitle(
        "Nearest-BBU distance CDF: global 4 km vs proportional area split",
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


def create_option_comparison_chart(summary, output_path):
    pool_counts = list(POOL_COUNTS)
    positions = np.arange(len(pool_counts))
    width = 0.34
    categories = (
        ("No feasible BBU", "rrhs_with_no_options", "#c44536"),
        ("Only one feasible BBU", "rrhs_with_one_option", "#e9a23b"),
        ("Multiple feasible BBUs", "rrhs_with_multiple_options", "#2a9d68"),
    )
    figure, axis = plt.subplots(figsize=(13, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    for scenario_offset, scenario_name in (
        (-width / 2, "Global, 4 km"),
        (width / 2, "Area split, 2/5 km"),
    ):
        bottoms = np.zeros(len(pool_counts), dtype=float)
        for category, summary_column, color in categories:
            values = []
            for pool_count in pool_counts:
                row = summary[
                    (summary["pool_count"] == pool_count)
                    & (summary["scenario"] == scenario_name)
                    & (summary["area"] == "All RRHs")
                ].iloc[0]
                values.append(row[summary_column])
            axis.bar(
                positions + scenario_offset,
                values,
                width,
                bottom=bottoms,
                color=color,
                edgecolor="white",
                linewidth=0.35,
                label=category if scenario_offset < 0 else None,
            )
            bottoms += np.asarray(values, dtype=float)

    axis.set_xticks(positions, [str(value) for value in pool_counts])
    axis.set_xlabel("Number of BBU pools")
    axis.set_ylabel("Number of RRHs (500 total)")
    axis.set_title(
        "RRH connection options under each scenario "
        "(left: global 4 km; right: area split 2/5 km)",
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


def create_area_split_load_chart(loads_by_scenario, output_path):
    """Plot BBU pool RRH load distributions for the proportional two-area split only."""
    data = [
        loads_by_scenario[("Area split, 2/5 km", pool_count)]
        for pool_count in POOL_COUNTS
    ]
    positions = list(range(1, len(POOL_COUNTS) + 1))

    figure, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    boxes = axis.boxplot(
        data,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showmeans=True,
        showfliers=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#333333",
            "markersize": 4.5,
        },
        medianprops={"color": "#222222", "linewidth": 1.3},
    )
    for box in boxes["boxes"]:
        box.set_facecolor("#e38b24")
        box.set_alpha(0.68)
    axis.set_xticks(positions, [str(value) for value in POOL_COUNTS])
    axis.set_xlabel("Number of BBU pools")
    axis.set_ylabel("RRHs assigned to nearest BBU")
    axis.set_title(
        "BBU load distributions: area split (2 km / 5 km)",
        loc="left",
        fontweight="bold",
    )
    axis.legend(
        handles=[
            Patch(facecolor="#e38b24", alpha=0.68, label="Area split, 2/5 km"),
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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_load_comparison_chart(loads_by_scenario, output_path):
    data = []
    positions = []
    colors = []
    for index, pool_count in enumerate(POOL_COUNTS):
        for scenario_name, color in (
            ("Global, 4 km", "#2878b5"),
            ("Area split, 2/5 km", "#e38b24"),
        ):
            data.append(loads_by_scenario[(scenario_name, pool_count)])
            positions.append(index * 2 + (1 if scenario_name == "Global, 4 km" else 2))
            colors.append(color)

    figure, axis = plt.subplots(figsize=(13, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    boxes = axis.boxplot(
        data,
        positions=positions,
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
        medianprops={"color": "#222222", "linewidth": 1.3},
    )
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.68)
    axis.set_xticks(
        [index * 2 + 1.5 for index in range(len(POOL_COUNTS))],
        [str(value) for value in POOL_COUNTS],
    )
    axis.set_xlabel("Number of BBU pools")
    axis.set_ylabel("RRHs assigned to nearest BBU")
    axis.set_title(
        "BBU load distributions: global 4 km vs area split 2/5 km",
        loc="left",
        fontweight="bold",
    )
    axis.legend(
        handles=[
            Patch(facecolor="#2878b5", alpha=0.68, label="Global, 4 km"),
            Patch(facecolor="#e38b24", alpha=0.68, label="Area split, 2/5 km"),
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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_pool_options_detail(pool_tables, pool_count, output_path):
    figure_width = max(15, pool_count * 0.42)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(figure_width, 11),
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    categories = (
        ("rrhs_only_feasible_option_count", "Only feasible option"),
        (
            "rrhs_nearest_with_alternatives_count",
            "Nearest, alternatives available",
        ),
        ("other_connectable_rrhs_count", "Connectable, not nearest"),
    )
    for axis, scenario_name in zip(axes, ("Global, 4 km", "Area split, 2/5 km")):
        table = pool_tables[scenario_name]
        positions = np.arange(len(table))
        width = 0.26
        for category_index, (column, label) in enumerate(categories):
            axis.bar(
                positions + (category_index - 1) * width,
                table[column].to_numpy(),
                width,
                color=OPTION_COLORS[category_index],
                label=label,
            )
        axis.set_xticks(
            positions,
            table["bbu_pool"],
            rotation=60,
            ha="right",
            fontsize=7,
        )
        axis.set_ylabel("RRHs")
        axis.set_title(scenario_name, loc="left", fontweight="bold")
        axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].set_xlabel("BBU pool")
    figure.suptitle(
        f"RRH connection options per BBU pool (K={pool_count})",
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


def create_pool_load_detail(pool_tables, pool_count, output_path):
    figure_width = max(15, pool_count * 0.42)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(figure_width, 11),
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    for axis, scenario_name in zip(axes, ("Global, 4 km", "Area split, 2/5 km")):
        table = pool_tables[scenario_name]
        positions = np.arange(len(table))
        colors = [
            AREA_COLORS[int(area_id) - 1]
            for area_id in table["bbu_area_id"]
        ]
        bars = axis.bar(
            positions,
            table["assigned_rrh_count"],
            color=colors,
            edgecolor="white",
            linewidth=0.4,
        )
        axis.bar_label(bars, padding=2, fontsize=7)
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
        axis.legend(
            handles=[
                Patch(
                    facecolor=AREA_COLORS[index],
                    label=f"Area {index + 1}: {area_name}",
                )
                for index, area_name in enumerate(
                    table.groupby("bbu_area_id")["bbu_area"].first().reindex(
                        [1, 2],
                        fill_value="",
                    )
                )
            ],
            loc="upper right",
            fontsize=8,
        )
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[1].set_xlabel("BBU pool")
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


def create_rrh_options_detail(
    rrh_tables,
    coordinates,
    pool_count,
    output_path,
):
    spatial_order = np.lexsort((coordinates[:, 1], coordinates[:, 0]))
    x_positions = np.arange(len(spatial_order))
    identifiers = np.asarray([
        str(identifier)
        for identifier in rrh_tables["Global, 4 km"]["rrh_id"]
    ])[spatial_order]
    tick_step = max(1, int(np.ceil(len(identifiers) / 35)))
    figure, axis = plt.subplots(figsize=(24, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    styles = (
        ("Global, 4 km", "#2878b5", "-"),
        ("Area split, 2/5 km", "#e38b24", "--"),
    )
    for scenario_name, color, linestyle in styles:
        counts = rrh_tables[scenario_name][
            "num_connectable_bbu_pools"
        ].to_numpy()[spatial_order]
        axis.plot(
            x_positions,
            counts,
            color=color,
            linestyle=linestyle,
            linewidth=0.8,
            alpha=0.75,
            label=scenario_name,
        )
        axis.scatter(
            x_positions,
            counts,
            color=color,
            s=8,
            alpha=0.65,
        )
    axis.set_xticks(
        x_positions[::tick_step],
        identifiers[::tick_step],
        rotation=90,
        fontsize=6,
    )
    axis.set_xlabel(
        "RRH identifier (ordered west-to-east; labels thinned for readability)"
    )
    axis.set_ylabel("Number of connectable BBU pools")
    axis.set_title(
        f"Connectable BBU pools per RRH (K={pool_count})",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.set_axisbelow(True)
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left", frameon=True, facecolor="white")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_scaled_pool_map(
    rrhs,
    coordinates,
    rrh_table,
    pool_table,
    territories,
    scenario_name,
    pool_count,
    output_path,
):
    identifiers = rrhs["rrh_id"].astype(str).to_numpy()
    if not np.array_equal(
        rrh_table["rrh_id"].astype(str).to_numpy(),
        identifiers,
    ):
        raise ValueError("RRH map rows do not match the scenario input order.")

    pool_ids = pool_table["bbu_pool"].astype(str).tolist()
    pool_positions = pool_table[["easting_m", "northing_m"]].to_numpy(dtype=float)
    pool_id_to_index = {
        pool_id: index for index, pool_id in enumerate(pool_ids)
    }
    assignment_column = (
        "assigned_bbu_pool"
        if "assigned_bbu_pool" in rrh_table
        else "nearest_bbu_pool"
    )
    assigned_indices = np.asarray([
        pool_id_to_index[pool_id]
        for pool_id in rrh_table[assignment_column].astype(str)
    ])
    assigned_coordinates = pool_positions[assigned_indices]
    colors = pool_colors(pool_count)
    rrh_colors = np.asarray([colors[index] for index in assigned_indices])
    pool_loads = pool_table["assigned_rrh_count"].to_numpy(dtype=int)
    pool_sizes = 80 + 20 * np.power(pool_loads, 1.5)
    cross_area_column = (
        "cross_area_assigned_link"
        if "cross_area_assigned_link" in rrh_table
        else "cross_area_link"
    )
    cross_area = rrh_table[cross_area_column].to_numpy(dtype=bool)

    figure, axis = plt.subplots(figsize=(14, 11), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    for area_index, territory in enumerate(territories):
        for polygon in territory["polygons"]:
            longitudes = polygon["outer_lonlat"][:, 0]
            latitudes = polygon["outer_lonlat"][:, 1]
            eastings, northings = Transformer.from_crs(
                "EPSG:4326",
                "EPSG:25831",
                always_xy=True,
            ).transform(longitudes, latitudes)
            axis.plot(
                np.asarray(eastings) / 1000,
                np.asarray(northings) / 1000,
                color=AREA_COLORS[area_index],
                linewidth=1.5,
                zorder=0,
            )
            for hole in polygon["holes_lonlat"]:
                hole_eastings, hole_northings = Transformer.from_crs(
                    "EPSG:4326",
                    "EPSG:25831",
                    always_xy=True,
                ).transform(hole[:, 0], hole[:, 1])
                axis.plot(
                    np.asarray(hole_eastings) / 1000,
                    np.asarray(hole_northings) / 1000,
                    color=AREA_COLORS[area_index],
                    linewidth=1.0,
                    linestyle=":",
                    zorder=0,
                )

    segments = np.stack(
        (coordinates, assigned_coordinates),
        axis=1,
    ) / 1000
    same_area = ~cross_area
    if same_area.any():
        axis.add_collection(
            LineCollection(
                segments[same_area],
                colors=rrh_colors[same_area],
                linewidths=0.35,
                linestyles="dotted",
                alpha=0.15,
                zorder=1,
            )
        )
    if cross_area.any():
        axis.add_collection(
            LineCollection(
                segments[cross_area],
                colors="#7b3294",
                linewidths=0.65,
                linestyles="dashed",
                alpha=0.55,
                zorder=2,
            )
        )
    axis.scatter(
        coordinates[:, 0] / 1000,
        coordinates[:, 1] / 1000,
        color="#aeb7c2",
        s=5,
        alpha=0.5,
        edgecolors="none",
        rasterized=True,
        zorder=3,
    )
    axis.scatter(
        pool_positions[:, 0] / 1000,
        pool_positions[:, 1] / 1000,
        marker="*",
        s=pool_sizes,
        color="black",
        edgecolors="white",
        linewidths=0.7,
        zorder=5,
    )
    for index, (easting, northing) in enumerate(pool_positions):
        axis.annotate(
            pool_ids[index],
            (easting / 1000, northing / 1000),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=6,
            fontweight="bold",
            color="black",
            bbox={
                "boxstyle": "round,pad=0.1",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
            zorder=6,
        )

    area_counts = np.bincount(
        pool_table["bbu_area_id"].to_numpy(dtype=int) - 1,
        minlength=2,
    )
    load_legend_values = sorted({
        int(pool_loads.min()),
        int(np.median(pool_loads)),
        int(pool_loads.max()),
    })
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#aeb7c2",
            markeredgecolor="none",
            markersize=4,
            label="RRHs (background reference)",
        ),
        Line2D(
            [0],
            [0],
            color="#8492a3",
            linewidth=0.6,
            linestyle="dotted",
            label="Same-area assignments",
        ),
        Line2D(
            [0],
            [0],
            color="#7b3294",
            linewidth=0.8,
            linestyle="dashed",
            label="Cross-area assignments",
        ),
    ]
    legend_handles.extend(
        Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markerfacecolor="black",
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=min(
                16.0,
                3.0 + 0.18 * float(np.sqrt(80 + 20 * load**1.5)),
            ),
            label=f"Assigned RRHs: {load}",
        )
        for load in load_legend_values
    )
    legend_handles.extend(
        Line2D(
            [0],
            [0],
            color=AREA_COLORS[index],
            linewidth=1.5,
            label=f"Area {index + 1}: {territories[index]['name']}",
        )
        for index in range(2)
    )
    axis.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        fontsize=7,
    )
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.06)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.45)
    axis.set_xlabel("Easting (km)")
    axis.set_ylabel("Northing (km)")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.suptitle(
        f"{scenario_name} - BBU placement (K={pool_count})",
        x=0.08,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.93,
        f"{len(rrhs):,} RRHs | Mean assigned distance: "
        f"{rrh_table.get('assigned_distance_km', rrh_table['distance_to_nearest_bbu_km']).mean():.2f} km | "
        f"Maximum: "
        f"{rrh_table.get('assigned_distance_km', rrh_table['distance_to_nearest_bbu_km']).max():.2f} km | "
        f"Pools by area: {area_counts[0]}/{area_counts[1]}",
        fontsize=9,
        color="#4b5563",
    )
    axis.set_title(
        "Star area scales non-linearly with the number of RRHs assigned",
        loc="left",
        fontsize=9,
        color="#64748b",
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def create_detailed_visualizations(
    rrhs,
    coordinates,
    territories,
    reports_by_scenario,
    output_dir,
):
    output_dir = Path(output_dir)
    detail_dir = output_dir / "detailed"
    global_map_dir = output_dir / "maps_global4km"
    area_map_dir = output_dir / "maps_area2_5km"
    paths = []
    scenario_pairs = ("Global, 4 km", "Area split, 2/5 km")
    for pool_count in POOL_COUNTS:
        rrh_tables = {
            scenario: reports_by_scenario[scenario][pool_count]["rrh_table"]
            for scenario in scenario_pairs
        }
        pool_tables = {
            scenario: reports_by_scenario[scenario][pool_count]["pool_table"]
            for scenario in scenario_pairs
        }
        paths.append(create_pool_options_detail(
            pool_tables,
            pool_count,
            detail_dir / f"bbu_pool_options_comparison_k{pool_count}.png",
        ))
        paths.append(create_pool_load_detail(
            pool_tables,
            pool_count,
            detail_dir / f"bbu_pool_load_comparison_k{pool_count}.png",
        ))
        paths.append(create_rrh_options_detail(
            rrh_tables,
            coordinates,
            pool_count,
            detail_dir / f"rrh_options_comparison_k{pool_count}.png",
        ))
        for scenario_name, map_dir, title in (
            (scenario_pairs[0], global_map_dir, "Global, 4 km"),
            (scenario_pairs[1], area_map_dir, "Area split, 2/5 km"),
        ):
            report = reports_by_scenario[scenario_name][pool_count]
            paths.append(create_scaled_pool_map(
                rrhs,
                coordinates,
                report["rrh_table"],
                report["pool_table"],
                territories,
                title,
                pool_count,
                map_dir / f"bbu_pool_map_k{pool_count}.png",
            ))
    return paths


def run_analysis(
    scenario_path=DEFAULT_INPUT,
    boundary_path=DEFAULT_BOUNDARY,
    output_dir=DEFAULT_OUTPUTS,
    result_dir=DEFAULT_RESULTS,
):
    rrhs = load_scenario_rrhs(Path(scenario_path))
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
    territories = load_territories_from_kml(Path(boundary_path), transformer)
    zone_ids, snapped_count = classify_rrhs_by_territories(
        coordinates,
        territories,
    )
    area_counts = np.bincount(zone_ids, minlength=2)
    area_limits_m = np.asarray(AREA_LIMITS_KM, dtype=float) * 1000
    per_rrh_area_limits_m = area_limits_m[zone_ids]
    global_limits_km = np.full(len(rrhs), GLOBAL_LIMIT_KM, dtype=float)
    split_limits_km = np.asarray(AREA_LIMITS_KM, dtype=float)[zone_ids]
    output_root = Path(output_dir)
    result_root = Path(result_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    scenario_names = ("Global, 4 km", "Area split, 2/5 km")
    nearest_tables = []
    pair_tables = []
    summary_rows = []
    loads_by_scenario = {}
    reports_by_scenario = {name: {} for name in scenario_names}

    for pool_count in POOL_COUNTS:
        print(f"Analyzing K={pool_count}...")
        quotas = compute_proportional_quotas(zone_ids, pool_count)
        global_medoids, _, _ = allocate_nearest_pools(
            coordinates,
            pool_count,
            max_distance_m=GLOBAL_LIMIT_KM * 1000,
        )
        area_medoids = select_area_constrained_medoids(
            coordinates,
            zone_ids,
            quotas,
            per_rrh_area_limits_m,
        )

        scenario_data = {}
        for scenario_name, medoids, rrh_limits_km in (
            (scenario_names[0], global_medoids, global_limits_km),
            (scenario_names[1], area_medoids, split_limits_km),
        ):
            rrh_table, pool_table, pair_table, distances_km, pool_zones = (
                analyze_scenario(
                    rrhs,
                    coordinates,
                    zone_ids,
                    territories,
                    medoids,
                    rrh_limits_km,
                    scenario_name,
                )
            )
            rrh_table.insert(0, "pool_count", pool_count)
            pool_table.insert(0, "pool_count", pool_count)
            pair_table.insert(0, "pool_count", pool_count)
            rrh_table.to_csv(
                result_root
                / f"rrh_connectivity_{'global4km' if scenario_name == scenario_names[0] else 'area2_5km'}_k{pool_count}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            pool_table.to_csv(
                result_root
                / f"bbu_connectivity_{'global4km' if scenario_name == scenario_names[0] else 'area2_5km'}_k{pool_count}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            scenario_loads = pool_table["assigned_rrh_count"].to_numpy(dtype=int)
            pool_location_table = pool_table[[
                "bbu_pool",
                "bbu_area_id",
                "bbu_area",
                "site_id",
                "latitude",
                "longitude",
                "easting_m",
                "northing_m",
                "assigned_rrh_count",
            ]]
            pool_location_table.to_csv(
                result_root
                / f"bbu_pool_locations_{'global4km' if scenario_name == scenario_names[0] else 'area2_5km'}_k{pool_count}.csv",
                index=False,
                encoding="utf-8-sig",
            )

            nearest_tables.append(rrh_table)
            pair_tables.append(pair_table)
            loads_by_scenario[(scenario_name, pool_count)] = scenario_loads
            scenario_data[scenario_name] = {
                "rrh_table": rrh_table,
                "pool_table": pool_table,
                "pair_table": pair_table,
                "distances_km": distances_km,
                "pool_zones": pool_zones,
                "loads": scenario_loads,
            }
            reports_by_scenario[scenario_name][pool_count] = {
                "rrh_table": rrh_table,
                "pool_table": pool_table,
            }

        for scenario_name in scenario_names:
            data = scenario_data[scenario_name]
            rrh_table = data["rrh_table"]
            pool_table = data["pool_table"]
            for area_id in (1, 2, 0):
                if area_id:
                    rrh_mask = rrh_table["rrh_area_id"].to_numpy() == area_id
                    pool_mask = pool_table["bbu_area_id"].to_numpy() == area_id
                    area_label = f"Area {area_id}: {territories[area_id - 1]['name']}"
                    area_limit = AREA_LIMITS_KM[area_id - 1]
                else:
                    rrh_mask = np.ones(len(rrh_table), dtype=bool)
                    pool_mask = np.ones(len(pool_table), dtype=bool)
                    area_label = "All RRHs"
                    area_limit = np.nan
                distances = rrh_table.loc[
                    rrh_mask,
                    "distance_to_nearest_bbu_km",
                ]
                option_counts = rrh_table.loc[
                    rrh_mask,
                    "num_connectable_bbu_pools",
                ]
                scenario_limits_for_area = (
                    np.full(int(rrh_mask.sum()), GLOBAL_LIMIT_KM)
                    if scenario_name == scenario_names[0]
                    else (
                        split_limits_km[rrh_mask]
                        if area_id
                        else split_limits_km
                    )
                )
                target_limits_for_area = (
                    np.asarray(AREA_LIMITS_KM)[zone_ids[rrh_mask]]
                    if area_id
                    else split_limits_km
                )
                summary_rows.append({
                    "pool_count": pool_count,
                    "scenario": scenario_name,
                    "area": area_label,
                    "area_rrh_count": int(rrh_mask.sum()),
                    "area_bbu_count": int(pool_mask.sum()),
                    "proportional_bbu_quota": (
                        int(quotas[area_id - 1]) if area_id and scenario_name == scenario_names[1]
                        else np.nan
                    ),
                    "area_rrh_share_pct": (
                        float(area_counts[area_id - 1] / len(rrhs) * 100)
                        if area_id
                        else 100.0
                    ),
                    "area_bbu_share_pct": (
                        float(pool_mask.sum() / pool_count * 100)
                    ),
                    "applied_limit_km": (
                        GLOBAL_LIMIT_KM
                        if scenario_name == scenario_names[0]
                        else area_limit
                    ),
                    "area_comparison_target_km": area_limit,
                    "mean_nearest_distance_km": float(distances.mean()),
                    "median_nearest_distance_km": float(distances.median()),
                    "p95_nearest_distance_km": float(distances.quantile(0.95)),
                    "max_nearest_distance_km": float(distances.max()),
                    "rrhs_exceeding_scenario_limit": int(
                        (
                            distances.to_numpy()
                            > scenario_limits_for_area
                        ).sum()
                    ),
                    "rrhs_exceeding_area_targets_2_5km": int(
                        (
                            distances.to_numpy()
                            > target_limits_for_area
                        ).sum()
                    ),
                    "rrhs_with_no_options": int((option_counts == 0).sum()),
                    "rrhs_with_one_option": int((option_counts == 1).sum()),
                    "rrhs_with_multiple_options": int((option_counts > 1).sum()),
                    "cross_area_nearest_links": int(
                        rrh_table.loc[rrh_mask, "cross_area_link"].sum()
                    ),
                    "mean_bbu_load": float(
                        pool_table.loc[pool_mask, "assigned_rrh_count"].mean()
                    ),
                    "min_bbu_load": int(
                        pool_table.loc[pool_mask, "assigned_rrh_count"].min()
                    ),
                    "max_bbu_load": int(
                        pool_table.loc[pool_mask, "assigned_rrh_count"].max()
                    ),
                    "std_bbu_load": float(
                        pool_table.loc[pool_mask, "assigned_rrh_count"].std(ddof=0)
                    ),
                    "rrhs_snapped_to_area_boundary": int(snapped_count),
                })

        global_table = scenario_data[scenario_names[0]]["rrh_table"]
        split_table = scenario_data[scenario_names[1]]["rrh_table"]
        print(
            f"  proportional quotas={quotas}; "
            f"global/split mean distance="
            f"{global_table['distance_to_nearest_bbu_km'].mean():.3f}/"
            f"{split_table['distance_to_nearest_bbu_km'].mean():.3f} km; "
            f"global/split cross-area nearest links="
            f"{global_table['cross_area_link'].sum()}/"
            f"{split_table['cross_area_link'].sum()}"
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = result_root / "area_distance_comparison_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    nearest_data = pd.concat(nearest_tables, ignore_index=True)
    nearest_data_path = result_root / "rrh_nearest_bbu_comparison.csv"
    nearest_data.to_csv(nearest_data_path, index=False, encoding="utf-8-sig")
    pair_data_path = result_root / "rrh_bbu_pair_distances_comparison.csv"
    pd.concat(pair_tables, ignore_index=True).to_csv(
        pair_data_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.4f",
    )

    cdf_path = create_comparison_cdf(
        nearest_data,
        area_counts,
        territories,
        output_root / "nearest_bbu_distance_cdf_global4km_vs_area2_5km.png",
    )
    area_cdf_path = create_area_split_cdf(
        nearest_data,
        area_counts,
        territories,
        output_root / "nearest_bbu_distance_cdf_area2_5km.png",
    )
    option_path = create_option_comparison_chart(
        summary,
        output_root / "rrh_connectivity_options_global4km_vs_area2_5km.png",
    )
    load_path = create_load_comparison_chart(
        loads_by_scenario,
        output_root / "bbu_load_distribution_global4km_vs_area2_5km.png",
    )
    area_load_path = create_area_split_load_chart(
        loads_by_scenario,
        output_root / "bbu_load_distribution_area2_5km.png",
    )
    detail_paths = create_detailed_visualizations(
        rrhs,
        coordinates,
        territories,
        reports_by_scenario,
        output_root,
    )
    print(f"CDF comparison: {cdf_path.resolve()}")
    print(f"Area-split CDF: {area_cdf_path.resolve()}")
    print(f"RRH option comparison: {option_path.resolve()}")
    print(f"Pool load comparison: {load_path.resolve()}")
    print(f"Area-split pool load: {area_load_path.resolve()}")
    print(f"Detailed pool/RRH plots and scaled maps: {len(detail_paths)} files")
    print(f"Summary: {summary_path.resolve()}")
    print(f"Pair distances: {pair_data_path.resolve()}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare a global 4 km BBU deployment with an area-proportional "
            "deployment using 2 km and 5 km area limits."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    run_analysis(
        scenario_path=args.scenario,
        boundary_path=args.boundary,
        output_dir=args.output_dir,
        result_dir=args.result_dir,
    )


if __name__ == "__main__":
    main()
