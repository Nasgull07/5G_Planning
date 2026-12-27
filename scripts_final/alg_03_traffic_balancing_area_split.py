#!/usr/bin/env python3
"""Balance peak-hour traffic across area-constrained BBU pools."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pyproj import Transformer

if __package__:
    from .cmp_04_realistic_weekday_traffic_analysis import (
        POOL_COUNTS,
        SAMPLES_PER_DAY,
        SAMPLES_PER_HOUR,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
        build_global_10min_profile,
        build_mean_weekday_traffic,
        find_global_peak,
    )
    from .alg_02_traffic_balancing_peak import (
        assign_rrhs,
        build_connection_records,
        refine_traffic_assignment,
    )
    from .util_generate_rrh_traffic_load import generate_traffic_load
else:
    from cmp_04_realistic_weekday_traffic_analysis import (
        POOL_COUNTS,
        SAMPLES_PER_DAY,
        SAMPLES_PER_HOUR,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
        build_global_10min_profile,
        build_mean_weekday_traffic,
        find_global_peak,
    )
    from alg_02_traffic_balancing_peak import (
        assign_rrhs,
        build_connection_records,
        refine_traffic_assignment,
    )
    from util_generate_rrh_traffic_load import generate_traffic_load


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_FILE = (
    BASE_DIR / "_shared" / "data" / "processed" / "scenario_sites.csv"
)
DEFAULT_SCHEDULE_FILE = (
    BASE_DIR / "_shared" / "data" / "input" / "traffic_schedule.csv"
)
DEFAULT_ASSIGNMENTS_DIR = (
    BASE_DIR / "scripts_final" / "results" / "area_load_balance_comparison"
)
DEFAULT_RESULT_DIR = (
    BASE_DIR / "scripts_final" / "results" / "area_split_load_balancing"
)
DEFAULT_OUTPUT_DIR = (
    BASE_DIR / "scripts_final" / "outputs" / "area_split_load_balancing"
)

DISTANCE_ONLY = "Area split, nearest-pool assignment"
RRH_COUNT_BALANCED = "Area split, RRH-count balanced"
TRAFFIC_BALANCED = "Area split, traffic balanced"
STRATEGIES = (DISTANCE_ONLY, RRH_COUNT_BALANCED, TRAFFIC_BALANCED)
SCENARIO_COLORS = {
    DISTANCE_ONLY: "#2878b5",
    RRH_COUNT_BALANCED: "#e38b24",
    TRAFFIC_BALANCED: "#2a9d68",
}
AREA_LIMITS_KM = {1: 2.0, 2: 5.0}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def _read_json_list(value, field, rrh_id):
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid {field} JSON for RRH {rrh_id!r}.") from error
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"{field} must be a non-empty list for RRH {rrh_id!r}.")
    values = [str(item).strip() for item in parsed]
    if any(not item for item in values) or len(set(values)) != len(values):
        raise ValueError(f"{field} contains empty or duplicate values for {rrh_id!r}.")
    return values


def build_area_constrained_records(assignments, pool_locations, scenario_sites):
    """Build exact-distance feasible links from the RRH-balanced pool layout."""
    required_assignments = {
        "rrh_id",
        "rrh_area_id",
        "distance_limit_km",
        "assigned_bbu_pool",
        "connectable_bbu_pools",
        "num_connectable_bbu_pools",
    }
    missing = required_assignments - set(assignments.columns)
    if missing:
        raise ValueError(
            f"RRH-balanced assignments are missing columns: {sorted(missing)}"
        )
    required_pools = {"bbu_pool", "easting_m", "northing_m"}
    missing = required_pools - set(pool_locations.columns)
    if missing:
        raise ValueError(
            f"Pool locations are missing columns: {sorted(missing)}"
        )
    if assignments["rrh_id"].isna().any() or assignments["rrh_id"].duplicated().any():
        raise ValueError("RRH assignment IDs must be present and unique.")
    if pool_locations["bbu_pool"].isna().any() or pool_locations[
        "bbu_pool"
    ].duplicated().any():
        raise ValueError("BBU pool IDs must be present and unique.")

    required_sites = {"rrh_id", "latitude", "longitude"}
    missing = required_sites - set(scenario_sites.columns)
    if missing:
        raise ValueError(f"Scenario sites are missing columns: {sorted(missing)}")
    if scenario_sites["rrh_id"].isna().any() or scenario_sites[
        "rrh_id"
    ].duplicated().any():
        raise ValueError("Scenario RRH IDs must be present and unique.")

    expected_rrhs = set(scenario_sites["rrh_id"].astype(str))
    assignment_rrhs = set(assignments["rrh_id"].astype(str))
    if expected_rrhs != assignment_rrhs:
        raise ValueError(
            "Scenario and RRH-balanced assignment IDs do not match; "
            f"missing={len(expected_rrhs - assignment_rrhs)}, "
            f"unexpected={len(assignment_rrhs - expected_rrhs)}."
        )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:25831",
        always_xy=True,
    )
    eastings, northings = transformer.transform(
        scenario_sites["longitude"].astype(float).tolist(),
        scenario_sites["latitude"].astype(float).tolist(),
    )
    rrh_coordinates = {
        str(rrh_id): (float(easting), float(northing))
        for rrh_id, easting, northing in zip(
            scenario_sites["rrh_id"],
            eastings,
            northings,
        )
    }
    pool_coordinates = {
        str(row.bbu_pool): (float(row.easting_m), float(row.northing_m))
        for row in pool_locations.itertuples(index=False)
    }
    all_pool_ids = set(pool_coordinates)
    prepared_rows = []
    for row in assignments.to_dict("records"):
        rrh_id = str(row["rrh_id"])
        area_id = int(row["rrh_area_id"])
        limit_km = float(row["distance_limit_km"])
        expected_limit = AREA_LIMITS_KM.get(area_id)
        if expected_limit is None or not math.isclose(
            limit_km,
            expected_limit,
            rel_tol=0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"RRH {rrh_id!r} has an unexpected area distance limit."
            )
        feasible_pools = _read_json_list(
            row["connectable_bbu_pools"],
            "connectable_bbu_pools",
            rrh_id,
        )
        unknown_pools = set(feasible_pools) - all_pool_ids
        if unknown_pools:
            raise ValueError(
                f"RRH {rrh_id!r} references unknown BBU pools: "
                f"{sorted(unknown_pools)}"
            )
        if len(feasible_pools) != int(row["num_connectable_bbu_pools"]):
            raise ValueError(
                f"RRH {rrh_id!r} connectivity count does not match its pool list."
            )
        distances = []
        for pool_id in feasible_pools:
            distance_km = math.dist(
                rrh_coordinates[rrh_id],
                pool_coordinates[pool_id],
            ) / 1000
            if distance_km > limit_km + 1e-9:
                raise ValueError(
                    f"RRH {rrh_id!r} has a candidate pool beyond its "
                    f"{limit_km:g} km limit."
                )
            distances.append(distance_km)
        prepared_rows.append({
            "rrh_id": rrh_id,
            "site_id": rrh_id,
            "bbu_pool": str(row["assigned_bbu_pool"]),
            "feasible_bbu_pools": json.dumps(feasible_pools),
            "feasible_distances_km": json.dumps(distances),
            "max_allowed_distance_km": limit_km,
        })

    return build_connection_records(pd.DataFrame(prepared_rows))


def read_peak_traffic_rates(loads, rrh_ids, peak_time):
    required = {"rrh_id", "day_of_week", "time", "traffic_load_mbph"}
    missing = required - set(loads.columns)
    if missing:
        raise ValueError(f"Traffic loads are missing columns: {sorted(missing)}")
    selected = loads.loc[
        loads["day_of_week"].isin(WEEKDAYS)
        & (loads["time"] == peak_time),
        ["rrh_id", "day_of_week", "traffic_load_mbph"],
    ].copy()
    if selected.empty or selected.duplicated(["rrh_id", "day_of_week"]).any():
        raise ValueError(f"Missing or duplicate weekday traffic at {peak_time}.")
    selected["traffic_load_mbph"] = pd.to_numeric(
        selected["traffic_load_mbph"],
        errors="raise",
    )
    if (
        not np.isfinite(selected["traffic_load_mbph"].to_numpy(dtype=float)).all()
        or (selected["traffic_load_mbph"] < 0).any()
    ):
        raise ValueError("Peak traffic rates must be finite and non-negative.")
    expected_rrhs = {str(rrh_id) for rrh_id in rrh_ids}
    observed_rrhs = set(selected["rrh_id"].astype(str))
    if expected_rrhs != observed_rrhs:
        raise ValueError("Peak traffic RRH IDs do not match the scenario.")
    days_per_rrh = selected.groupby("rrh_id")["day_of_week"].nunique()
    if len(days_per_rrh) != len(expected_rrhs) or (
        days_per_rrh != len(WEEKDAYS)
    ).any():
        raise ValueError("Every RRH needs one peak sample for each weekday.")
    return selected.groupby("rrh_id")["traffic_load_mbph"].mean().to_dict()


def _normalize_baseline_assignments(assignments, pool_count, strategy):
    required = {
        "rrh_id",
        "rrh_area_id",
        "rrh_area",
        "distance_limit_km",
        "nearest_bbu_pool",
        "distance_to_nearest_bbu_km",
        "num_connectable_bbu_pools",
        "assigned_bbu_pool",
        "assigned_distance_km",
    }
    missing = required - set(assignments.columns)
    if missing:
        raise ValueError(
            f"{strategy} assignments are missing columns: {sorted(missing)}"
        )
    result = assignments.copy()
    result["pool_count"] = pool_count
    result["scenario"] = strategy
    result["reassigned_from_nearest"] = (
        result["assigned_bbu_pool"].astype(str)
        != result["nearest_bbu_pool"].astype(str)
    )
    return result


def _validate_assignment(assignment, pool_count, expected_rrhs):
    if (
        len(assignment) != len(expected_rrhs)
        or set(assignment["rrh_id"].astype(str)) != expected_rrhs
        or assignment["rrh_id"].duplicated().any()
    ):
        raise ValueError(
            f"K={pool_count}, {assignment['scenario'].iloc[0]} "
            "must assign every RRH exactly once."
        )
    distances = assignment["assigned_distance_km"].to_numpy(dtype=float)
    limits = assignment["distance_limit_km"].to_numpy(dtype=float)
    if (
        not np.isfinite(distances).all()
        or not np.isfinite(limits).all()
        or np.any(distances < 0)
        or np.any(distances > limits + 1e-9)
    ):
        raise ValueError(
            f"K={pool_count}, {assignment['scenario'].iloc[0]} "
            "violates an RRH's 2/5 km distance limit."
        )


def _build_pool_profiles(assignments, profile_data, pool_ids):
    merged = assignments.merge(
        profile_data[["rrh_id", *TRAFFIC_COLUMNS]],
        on="rrh_id",
        how="inner",
        validate="one_to_one",
    )
    profile = (
        merged.groupby("assigned_bbu_pool")[list(TRAFFIC_COLUMNS)]
        .sum()
        .reindex(pool_ids, fill_value=0.0)
    )
    if len(profile) != len(pool_ids):
        raise ValueError("Pool traffic data does not match the deployed BBU pools.")
    profile.index.name = "assigned_bbu_pool"
    return profile.reset_index()


def _traffic_cv_by_time(pool_profile, pool_count, strategy):
    values = pool_profile[list(TRAFFIC_COLUMNS)].to_numpy(dtype=float)
    mean = values.mean(axis=0)
    standard_deviation = values.std(axis=0)
    cv = np.divide(
        standard_deviation,
        mean,
        out=np.zeros_like(standard_deviation),
        where=mean > 0,
    ) * 100
    return pd.DataFrame({
        "pool_count": pool_count,
        "scenario": strategy,
        "sample_index": np.arange(SAMPLES_PER_DAY),
        "time": TIME_LABELS,
        "network_traffic_mb": values.sum(axis=0),
        "mean_bbu_traffic_mb": mean,
        "std_bbu_traffic_mb": standard_deviation,
        "traffic_cv_pct": cv,
        "max_bbu_traffic_mb": values.max(axis=0),
        "min_bbu_traffic_mb": values.min(axis=0),
    })


def build_comparison_metrics(
    assignments,
    pool_profile,
    pool_locations,
    peak_index,
):
    strategy = assignments["scenario"].iloc[0]
    pool_count = int(assignments["pool_count"].iloc[0])
    pool_ids = pool_locations["bbu_pool"].astype(str).tolist()
    counts = (
        assignments.groupby("assigned_bbu_pool")
        .size()
        .reindex(pool_ids, fill_value=0)
    )
    distances = assignments["assigned_distance_km"].to_numpy(dtype=float)
    distance_to_nearest = pd.to_numeric(
        assignments["distance_to_nearest_bbu_km"],
        errors="raise",
    ).to_numpy(dtype=float)
    distance_penalties = np.maximum(distances - distance_to_nearest, 0.0)
    traffic_by_pool = pool_profile.set_index("assigned_bbu_pool").reindex(
        pool_ids,
        fill_value=0.0,
    )
    peak_traffic_mb = traffic_by_pool[TRAFFIC_COLUMNS[peak_index]].to_numpy(
        dtype=float
    )
    time_metrics = _traffic_cv_by_time(pool_profile, pool_count, strategy)
    cv_by_time = time_metrics["traffic_cv_pct"].to_numpy(dtype=float)
    peak_cv = float(cv_by_time[peak_index])
    mean_peak = float(peak_traffic_mb.mean())
    peak_std = float(peak_traffic_mb.std(ddof=0))

    summary = {
        "pool_count": pool_count,
        "scenario": strategy,
        "rrh_count": len(assignments),
        "mean_distance_km": float(distances.mean()),
        "median_distance_km": float(np.median(distances)),
        "p95_distance_km": float(np.quantile(distances, 0.95)),
        "max_distance_km": float(distances.max()),
        "mean_distance_penalty_vs_nearest_km": float(distance_penalties.mean()),
        "rrhs_not_on_nearest_pool": int(
            assignments["reassigned_from_nearest"].sum()
        ),
        "mean_rrhs_per_pool": float(counts.mean()),
        "std_rrhs_per_pool": float(counts.std(ddof=0)),
        "min_rrhs_per_pool": int(counts.min()),
        "max_rrhs_per_pool": int(counts.max()),
        "rrh_count_range": int(counts.max() - counts.min()),
        "global_peak_time": TIME_LABELS[peak_index],
        "mean_peak_traffic_gb_per_10min": mean_peak / 1000,
        "std_peak_traffic_gb_per_10min": peak_std / 1000,
        "peak_traffic_cv_pct": peak_cv,
        "max_peak_traffic_gb_per_10min": float(peak_traffic_mb.max() / 1000),
        "min_peak_traffic_gb_per_10min": float(peak_traffic_mb.min() / 1000),
        "mean_daily_traffic_cv_pct": float(cv_by_time.mean()),
        "max_daily_traffic_cv_pct": float(cv_by_time.max()),
    }
    pool_metrics = pd.DataFrame({
        "pool_count": pool_count,
        "scenario": strategy,
        "assigned_bbu_pool": pool_ids,
        "rrh_count": counts.to_numpy(dtype=int),
        "traffic_at_peak_mb_per_10min": peak_traffic_mb,
        "traffic_at_peak_gb_per_10min": peak_traffic_mb / 1000,
    })
    pool_mean_distance = (
        assignments.groupby("assigned_bbu_pool")["assigned_distance_km"]
        .mean()
        .reindex(pool_ids)
    )
    pool_metrics["mean_assigned_distance_km"] = pool_mean_distance.to_numpy()
    return summary, pool_metrics, time_metrics


def plot_distance_cdfs(assignments, output_file):
    figure, axes = plt.subplots(
        len(POOL_COUNTS),
        len(AREA_LIMITS_KM),
        figsize=(18, 19),
        sharey=True,
        constrained_layout=True,
    )
    area_labels = (
        assignments[["rrh_area_id", "rrh_area"]]
        .drop_duplicates()
        .set_index("rrh_area_id")["rrh_area"]
        .to_dict()
    )
    for row_index, pool_count in enumerate(POOL_COUNTS):
        for column_index, (area_id, limit_km) in enumerate(AREA_LIMITS_KM.items()):
            axis = axes[row_index, column_index]
            for strategy in STRATEGIES:
                selected = assignments.loc[
                    (assignments["pool_count"] == pool_count)
                    & (assignments["scenario"] == strategy)
                    & (assignments["rrh_area_id"] == area_id),
                    "assigned_distance_km",
                ].to_numpy(dtype=float)
                distances = np.sort(selected)
                cdf = np.arange(1, len(distances) + 1) / len(distances)
                axis.step(
                    distances,
                    cdf,
                    where="post",
                    color=SCENARIO_COLORS[strategy],
                    linewidth=1.8,
                    label=strategy,
                )
            axis.axvline(
                limit_km,
                color="#555555",
                linestyle=":",
                linewidth=1.2,
            )
            axis.set_xlim(0, limit_km * 1.05)
            axis.set_ylim(0, 1.02)
            axis.set_title(
                f"K={pool_count} · "
                f"{area_labels[area_id].split('(')[0].strip()} "
                f"(limit {limit_km:g} km)",
                loc="left",
                fontweight="bold",
            )
            axis.set_xlabel("Assigned RRH-to-BBU distance (km)")
            axis.grid(alpha=0.25)
        axes[row_index, 0].set_ylabel("Cumulative fraction of RRHs")
    figure.suptitle(
        "Assigned-distance CDF by zone and BBU count",
        x=0.04,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    axes[0, 0].legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=SCENARIO_COLORS[strategy],
                linewidth=2,
                label=strategy,
            )
            for strategy in STRATEGIES
        ],
        loc="lower right",
        fontsize=7,
        frameon=True,
        facecolor="white",
    )
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def plot_pool_bars(pool_metrics, metric, ylabel, title, output_file):
    figure, axes = plt.subplots(
        len(POOL_COUNTS),
        len(STRATEGIES),
        figsize=(22, 23),
        sharey="row",
        constrained_layout=True,
    )
    for row_index, pool_count in enumerate(POOL_COUNTS):
        for column_index, strategy in enumerate(STRATEGIES):
            axis = axes[row_index, column_index]
            selected = pool_metrics.loc[
                (pool_metrics["pool_count"] == pool_count)
                & (pool_metrics["scenario"] == strategy)
            ].sort_values("assigned_bbu_pool")
            labels = selected["assigned_bbu_pool"].astype(str).to_list()
            values = selected[metric].to_numpy(dtype=float)
            axis.bar(
                np.arange(len(values)),
                values,
                color=SCENARIO_COLORS[strategy],
                alpha=0.85,
                width=0.82,
            )
            axis.set_xticks(
                np.arange(len(labels)),
                labels,
                rotation=90,
                fontsize=5.5,
            )
            axis.set_title(
                f"K={pool_count} · {strategy}",
                loc="left",
                fontweight="bold",
            )
            axis.set_xlabel("BBU pool ID")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
        axes[row_index, 0].set_ylabel(ylabel)
    figure.suptitle(
        title,
        x=0.04,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def plot_traffic_cv_by_time(time_metrics, peak_index, output_file):
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(17, 12),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = axes.ravel()
    tick_indices = np.arange(0, SAMPLES_PER_DAY, 12)
    for axis, pool_count in zip(axes, POOL_COUNTS):
        selected_count = time_metrics.loc[
            time_metrics["pool_count"] == pool_count
        ]
        for strategy in STRATEGIES:
            selected = selected_count.loc[
                selected_count["scenario"] == strategy
            ].sort_values("sample_index")
            axis.plot(
                selected["sample_index"] / SAMPLES_PER_HOUR,
                selected["traffic_cv_pct"],
                color=SCENARIO_COLORS[strategy],
                linewidth=1.7,
                label=strategy,
            )
        axis.axvline(
            peak_index / SAMPLES_PER_HOUR,
            color="#333333",
            linestyle=":",
            linewidth=1,
        )
        axis.set_title(f"K={pool_count}", loc="left", fontweight="bold")
        axis.set_xticks(
            tick_indices / SAMPLES_PER_HOUR,
            [TIME_LABELS[index] for index in tick_indices],
            rotation=45,
        )
        axis.grid(alpha=0.25)
    axes[-1].axis("off")
    axes[0].set_ylabel("Traffic CV across pools (%)")
    axes[2].set_ylabel("Traffic CV across pools (%)")
    axes[4].set_ylabel("Traffic CV across pools (%)")
    axes[4].set_xlabel("Time of day")
    axes[3].set_xlabel("Time of day")
    figure.suptitle(
        "Per-pool traffic balance across the 144 weekday intervals",
        x=0.04,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    axes[-1].legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=SCENARIO_COLORS[strategy],
                linewidth=2,
                label=strategy,
            )
            for strategy in STRATEGIES
        ],
        loc="center",
        frameon=True,
        facecolor="white",
    )
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def run_area_split_traffic_balancing(
    scenario_file=DEFAULT_SCENARIO_FILE,
    schedule_file=DEFAULT_SCHEDULE_FILE,
    assignments_dir=DEFAULT_ASSIGNMENTS_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
    result_dir=DEFAULT_RESULT_DIR,
):
    scenario_sites = pd.read_csv(scenario_file, dtype={"rrh_id": str})
    expected_rrhs = set(scenario_sites["rrh_id"].astype(str))
    if not expected_rrhs:
        raise ValueError("Scenario file contains no RRHs.")

    output_root = Path(output_dir)
    result_root = Path(result_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)
    raw_load_path = result_root / "rrh_traffic_load_current_scenario.csv"
    generated_samples = generate_traffic_load(
        scenario_file=scenario_file,
        schedule_file=schedule_file,
        output_file=raw_load_path,
        assume_first_sample_at_midnight=True,
    )
    if generated_samples != len(expected_rrhs) * 7 * SAMPLES_PER_DAY:
        raise ValueError("Generated traffic sample count does not match the scenario.")
    loads = pd.read_csv(
        raw_load_path,
        dtype={"rrh_id": str, "day_of_week": str, "time": str},
    )
    scenario_metadata = scenario_sites.copy()
    scenario_metadata["site_id"] = scenario_metadata["rrh_id"]
    profile_data = build_mean_weekday_traffic(loads, scenario_metadata)
    global_profile = build_global_10min_profile(profile_data)
    peak_index, peak_traffic_mb = find_global_peak(global_profile)
    peak_time = TIME_LABELS[peak_index]
    peak_load_map = read_peak_traffic_rates(
        loads,
        expected_rrhs,
        peak_time,
    )
    assignment_dir = Path(assignments_dir)

    all_assignments = []
    all_pool_profiles = []
    all_pool_metrics = []
    all_time_metrics = []
    all_summaries = []
    for pool_count in POOL_COUNTS:
        nearest_path = (
            assignment_dir / f"rrh_assignments_nearest_pool_k{pool_count}.csv"
        )
        balanced_path = (
            assignment_dir
            / f"rrh_assignments_rrh_count_balanced_k{pool_count}.csv"
        )
        nearest_pools_path = (
            assignment_dir / f"bbu_rrh_counts_nearest_pool_k{pool_count}.csv"
        )
        balanced_pools_path = (
            assignment_dir
            / f"bbu_rrh_counts_rrh_count_balanced_k{pool_count}.csv"
        )
        nearest_raw = pd.read_csv(nearest_path, dtype={"rrh_id": str})
        balanced_raw = pd.read_csv(balanced_path, dtype={"rrh_id": str})
        nearest_pools = pd.read_csv(nearest_pools_path, dtype={"bbu_pool": str})
        balanced_pools = pd.read_csv(balanced_pools_path, dtype={"bbu_pool": str})
        if len(nearest_pools) != pool_count or len(balanced_pools) != pool_count:
            raise ValueError(f"K={pool_count} must have exactly {pool_count} pools.")

        nearest = _normalize_baseline_assignments(
            nearest_raw,
            pool_count,
            DISTANCE_ONLY,
        )
        count_balanced = _normalize_baseline_assignments(
            balanced_raw,
            pool_count,
            RRH_COUNT_BALANCED,
        )
        records = build_area_constrained_records(
            balanced_raw,
            balanced_pools,
            scenario_sites,
        )
        traffic_result = assign_rrhs(records, peak_load_map, method="traffic")
        traffic_result, refinement_moves = refine_traffic_assignment(
            records,
            peak_load_map,
            traffic_result,
        )
        traffic = traffic_result.merge(
            balanced_raw[[
                "rrh_id",
                "rrh_area_id",
                "rrh_area",
                "distance_limit_km",
                "nearest_bbu_pool",
                "distance_to_nearest_bbu_km",
            ]],
            on="rrh_id",
            how="inner",
            validate="one_to_one",
        ).rename(columns={
            "bbu_pool_id": "assigned_bbu_pool",
            "distance_km": "assigned_distance_km",
            "feasible_pool_count": "num_connectable_bbu_pools",
        })
        traffic["pool_count"] = pool_count
        traffic["scenario"] = TRAFFIC_BALANCED
        traffic["reassigned_from_nearest"] = (
            traffic["assigned_bbu_pool"].astype(str)
            != traffic["nearest_bbu_pool"].astype(str)
        )
        traffic["assigned_bbu_area_id"] = traffic["assigned_bbu_pool"].map(
            balanced_pools.set_index("bbu_pool")["bbu_area_id"]
        )

        strategy_inputs = (
            (DISTANCE_ONLY, nearest, nearest_pools),
            (RRH_COUNT_BALANCED, count_balanced, balanced_pools),
            (TRAFFIC_BALANCED, traffic, balanced_pools),
        )
        for strategy, assignment, pool_locations in strategy_inputs:
            _validate_assignment(assignment, pool_count, expected_rrhs)
            pool_ids = pool_locations["bbu_pool"].astype(str).tolist()
            if set(assignment["assigned_bbu_pool"].astype(str)) - set(pool_ids):
                raise ValueError(
                    f"K={pool_count}, {strategy} uses an unknown BBU pool."
                )
            all_assignments.append(assignment)
            pool_profile = _build_pool_profiles(
                assignment,
                profile_data,
                pool_ids,
            )
            pool_profile.insert(0, "scenario", strategy)
            pool_profile.insert(0, "pool_count", pool_count)
            all_pool_profiles.append(pool_profile)
            summary, pool_metrics, time_metrics = build_comparison_metrics(
                assignment,
                pool_profile,
                pool_locations,
                peak_index,
            )
            summary["local_refinement_moves"] = (
                refinement_moves if strategy == TRAFFIC_BALANCED else 0
            )
            all_summaries.append(summary)
            all_pool_metrics.append(pool_metrics)
            all_time_metrics.append(time_metrics)

    assignment_comparison = pd.concat(all_assignments, ignore_index=True)
    pool_traffic = pd.concat(all_pool_profiles, ignore_index=True)
    summary = pd.DataFrame(all_summaries)
    pool_metrics = pd.concat(all_pool_metrics, ignore_index=True)
    time_metrics = pd.concat(all_time_metrics, ignore_index=True)

    network_traffic = profile_data[list(TRAFFIC_COLUMNS)].sum(axis=0).to_numpy(
        dtype=float
    )
    for (pool_count, strategy), group in pool_traffic.groupby(
        ["pool_count", "scenario"]
    ):
        observed = group[list(TRAFFIC_COLUMNS)].sum(axis=0).to_numpy(dtype=float)
        if not np.allclose(observed, network_traffic, rtol=1e-12, atol=1e-6):
            raise ValueError(
                f"K={pool_count}, {strategy} does not conserve network traffic."
            )

    assignments_path = result_root / "rrh_assignments_area_split_comparison.csv"
    pool_traffic_path = result_root / "bbu_traffic_by_pool_10min_comparison.csv"
    pool_metrics_path = result_root / "bbu_pool_comparison_at_peak.csv"
    time_metrics_path = result_root / "bbu_traffic_balance_by_10min_comparison.csv"
    summary_path = result_root / "area_split_traffic_balance_summary.csv"
    assignment_comparison.to_csv(assignments_path, index=False)
    pool_traffic.to_csv(pool_traffic_path, index=False)
    pool_metrics.to_csv(pool_metrics_path, index=False)
    time_metrics.to_csv(time_metrics_path, index=False)
    summary.to_csv(summary_path, index=False)

    outputs = [
        plot_distance_cdfs(
            assignment_comparison,
            output_root / "assigned_distance_cdf_by_area.png",
        ),
        plot_pool_bars(
            pool_metrics,
            "rrh_count",
            "Assigned RRHs per BBU pool",
            "RRH count per BBU pool by assignment strategy",
            output_root / "rrh_count_per_pool_comparison.png",
        ),
        plot_pool_bars(
            pool_metrics,
            "traffic_at_peak_gb_per_10min",
            f"Traffic per pool (GB/10 min) at {peak_time}",
            f"Traffic per BBU pool at the global weekday peak ({peak_time})",
            output_root / "traffic_per_pool_at_peak_comparison.png",
        ),
        plot_traffic_cv_by_time(
            time_metrics,
            peak_index,
            output_root / "traffic_balance_cv_by_10min_comparison.png",
        ),
    ]

    print(
        f"Global weekday peak: {peak_time}, "
        f"{peak_traffic_mb / 1_000_000:.3f} TB/10 min."
    )
    print("Traffic CV at the peak by K and strategy:")
    print(
        summary.pivot(
            index="pool_count",
            columns="scenario",
            values="peak_traffic_cv_pct",
        ).round(2).to_string()
    )
    print(f"RRH assignments: {assignments_path.resolve()}")
    print(f"Per-pool profiles: {pool_traffic_path.resolve()}")
    print(f"Per-pool peak comparison: {pool_metrics_path.resolve()}")
    print(f"10-minute traffic balance: {time_metrics_path.resolve()}")
    print(f"Summary metrics: {summary_path.resolve()}")
    for output in outputs:
        print(f"Figure: {output.resolve()}")
    return {
        "peak_time": peak_time,
        "peak_traffic_mb": peak_traffic_mb,
        "assignments": assignment_comparison,
        "pool_traffic": pool_traffic,
        "pool_metrics": pool_metrics,
        "time_metrics": time_metrics,
        "summary": summary,
        "outputs": outputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO_FILE)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE_FILE)
    parser.add_argument(
        "--assignments-dir",
        type=Path,
        default=DEFAULT_ASSIGNMENTS_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    args = parser.parse_args()
    run_area_split_traffic_balancing(
        scenario_file=args.scenario,
        schedule_file=args.schedule,
        assignments_dir=args.assignments_dir,
        output_dir=args.output_dir,
        result_dir=args.result_dir,
    )


if __name__ == "__main__":
    main()
