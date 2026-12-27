#!/usr/bin/env python3
"""Analyze realistic weekday traffic profiles and current BBU traffic balance."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if __package__:
    from .util_generate_rrh_traffic_load import generate_traffic_load
else:
    from util_generate_rrh_traffic_load import generate_traffic_load


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_FILE = (
    BASE_DIR / "_shared" / "data" / "processed" / "scenario_sites.csv"
)
DEFAULT_SCHEDULE_FILE = (
    BASE_DIR / "_shared" / "data" / "input" / "traffic_schedule.csv"
)
DEFAULT_ASSIGNMENT_FILE = (
    BASE_DIR / "scripts_final" / "results" / "area_load_balance_comparison"
    / "rrh_assignments_comparison.csv"
)
DEFAULT_OUTPUT_DIR = (
    BASE_DIR / "scripts_final" / "outputs" / "realistic_weekday_traffic"
)
DEFAULT_RESULT_DIR = (
    BASE_DIR / "scripts_final" / "results" / "realistic_weekday_traffic"
)

TRAFFIC_CATEGORIES = ("Residential", "Mixed", "Office")
TECHNOLOGIES = ("4G", "5G")
SCENARIOS = (
    "Area split, nearest-pool assignment",
    "Area split, RRH-count balanced",
)
SAMPLES_PER_DAY = 144
SAMPLES_PER_HOUR = 6
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
TIME_LABELS = tuple(
    f"{index // SAMPLES_PER_HOUR:02d}:{(index % SAMPLES_PER_HOUR) * 10:02d}"
    for index in range(SAMPLES_PER_DAY)
)
TRAFFIC_COLUMNS = tuple(
    f"traffic_{time.replace(':', '_')}_mb" for time in TIME_LABELS
)
CATEGORY_COLORS = {
    "Residential": "#d55e00",
    "Mixed": "#009e73",
    "Office": "#0072b2",
    "Total network": "#222222",
}
PROFILE_COLORS = {
    ("4G", "Residential"): "#0072b2",
    ("4G", "Mixed"): "#56b4e9",
    ("4G", "Office"): "#009e73",
    ("5G", "Residential"): "#d55e00",
    ("5G", "Mixed"): "#e69f00",
    ("5G", "Office"): "#cc79a7",
}
POOL_COUNTS = (25, 30, 35, 40, 45)
POOL_COUNT_COLORS = ("#2878b5", "#e38b24", "#2a9d68", "#d34e8c", "#7056a8")


def build_realistic_profile_data(scenario, weekday_profiles):
    """Validate profiles against the realistic scenario and join by RRH ID."""
    capacity_columns = {"capacity_technology", "phy_capacity_max_mbph"}
    required_scenario = {"rrh_id", "traffic_category", *capacity_columns}
    required_profiles = {
        "rrh_id",
        "traffic_category",
        *capacity_columns,
        *TRAFFIC_COLUMNS,
    }
    missing_scenario = required_scenario - set(scenario.columns)
    missing_profiles = required_profiles - set(weekday_profiles.columns)
    if missing_scenario:
        raise ValueError(
            f"Scenario data is missing columns: {sorted(missing_scenario)}"
        )
    if missing_profiles:
        raise ValueError(
            f"Weekday profiles are missing columns: {sorted(missing_profiles)}"
        )
    for label, table in (("scenario", scenario), ("weekday profile", weekday_profiles)):
        if table["rrh_id"].isna().any() or table["rrh_id"].duplicated().any():
            raise ValueError(f"{label} RRH IDs must be present and unique.")

    scenario_ids = set(scenario["rrh_id"].astype(str))
    profile_ids = set(weekday_profiles["rrh_id"].astype(str))
    if scenario_ids != profile_ids:
        raise ValueError(
            "Scenario and weekday-profile RRH IDs do not match; "
            f"missing={len(scenario_ids - profile_ids)}, "
            f"unexpected={len(profile_ids - scenario_ids)}."
        )
    if not scenario["traffic_category"].isin(TRAFFIC_CATEGORIES).all():
        raise ValueError("Scenario contains an unsupported traffic category.")
    if not weekday_profiles["traffic_category"].isin(TRAFFIC_CATEGORIES).all():
        raise ValueError("Weekday profiles contain an unsupported traffic category.")

    metadata = scenario[
        ["rrh_id", "traffic_category", *capacity_columns]
    ].merge(
        weekday_profiles[
            ["rrh_id", "traffic_category", *capacity_columns]
        ],
        on="rrh_id",
        how="inner",
        suffixes=("_scenario", "_profile"),
        validate="one_to_one",
    )
    if not (
        metadata["traffic_category_scenario"]
        == metadata["traffic_category_profile"]
    ).all():
        raise ValueError("Weekday profiles use stale RRH traffic classifications.")
    if not (
        metadata["capacity_technology_scenario"]
        == metadata["capacity_technology_profile"]
    ).all():
        raise ValueError("Weekday profiles use stale RRH capacity technologies.")
    current_capacities = pd.to_numeric(
        metadata["phy_capacity_max_mbph_scenario"],
        errors="raise",
    ).to_numpy(dtype=float)
    profile_capacities = pd.to_numeric(
        metadata["phy_capacity_max_mbph_profile"],
        errors="raise",
    ).to_numpy(dtype=float)
    if not np.allclose(current_capacities, profile_capacities, rtol=1e-9, atol=1e-6):
        raise ValueError("Weekday profiles use stale RRH PHY capacities.")

    profile_columns = ["rrh_id", *TRAFFIC_COLUMNS]
    profile_data = scenario.merge(
        weekday_profiles[profile_columns],
        on="rrh_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    profile_data["rrh_id"] = profile_data["rrh_id"].astype(str)
    profile_data.loc[:, list(TRAFFIC_COLUMNS)] = profile_data.loc[
        :, list(TRAFFIC_COLUMNS)
    ].apply(pd.to_numeric, errors="raise")
    values = profile_data.loc[:, TRAFFIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Weekday traffic volumes must be finite and non-negative.")
    return profile_data


def build_mean_weekday_traffic(loads, assignments):
    """Return each RRH's mean weekday traffic volume for every 10-minute slot."""
    required_loads = {
        "rrh_id",
        "day_of_week",
        "time",
        "traffic_load_mbph",
    }
    missing_loads = required_loads - set(loads.columns)
    if missing_loads:
        raise ValueError(
            f"Traffic-load data is missing columns: {sorted(missing_loads)}"
        )
    required_assignments = {
        "rrh_id",
        "site_id",
        "traffic_category",
        "capacity_technology",
    }
    missing_assignments = required_assignments - set(assignments.columns)
    if missing_assignments:
        raise ValueError(
            f"Scenario data is missing columns: {sorted(missing_assignments)}"
        )
    if assignments["rrh_id"].isna().any() or assignments["rrh_id"].duplicated().any():
        raise ValueError("Scenario RRH IDs must be present and unique.")

    weekday_loads = loads.loc[
        loads["day_of_week"].isin(WEEKDAYS),
        ["rrh_id", "day_of_week", "time", "traffic_load_mbph"],
    ].copy()
    if weekday_loads.empty:
        raise ValueError("Traffic-load data has no weekday samples.")
    if weekday_loads[["rrh_id", "day_of_week", "time"]].isna().any().any():
        raise ValueError("Weekday traffic data contains empty sample keys.")
    if weekday_loads.duplicated(["rrh_id", "day_of_week", "time"]).any():
        raise ValueError("Weekday traffic data contains duplicate samples.")
    if set(weekday_loads["time"]) != set(TIME_LABELS):
        raise ValueError(
            "Weekday traffic data must contain all 144 ten-minute samples."
        )

    expected_rrhs = set(assignments["rrh_id"].astype(str))
    observed_rrhs = set(weekday_loads["rrh_id"].astype(str))
    if observed_rrhs != expected_rrhs:
        raise ValueError(
            "Traffic-load RRHs do not match the scenario; "
            f"missing={len(expected_rrhs - observed_rrhs)}, "
            f"unexpected={len(observed_rrhs - expected_rrhs)}."
        )
    sample_counts = weekday_loads.groupby(
        ["rrh_id", "day_of_week"]
    )["time"].nunique()
    if len(sample_counts) != len(expected_rrhs) * len(WEEKDAYS):
        raise ValueError(
            "Every RRH must have traffic samples for all five weekdays."
        )
    if (sample_counts != SAMPLES_PER_DAY).any():
        raise ValueError(
            "Every RRH must have all 144 samples on each weekday."
        )

    weekday_loads["traffic_load_mbph"] = pd.to_numeric(
        weekday_loads["traffic_load_mbph"], errors="raise"
    )
    rates = weekday_loads["traffic_load_mbph"].to_numpy(dtype=float)
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Traffic loads must be finite and non-negative.")
    weekday_loads["traffic_volume_mb"] = (
        weekday_loads["traffic_load_mbph"] / SAMPLES_PER_HOUR
    )
    mean_volumes = weekday_loads.groupby(
        ["rrh_id", "time"], as_index=False
    )["traffic_volume_mb"].mean()
    volume_wide = mean_volumes.pivot(
        index="rrh_id",
        columns="time",
        values="traffic_volume_mb",
    ).reindex(
        index=assignments["rrh_id"].astype(str),
        columns=TIME_LABELS,
    )
    if volume_wide.isna().any().any():
        raise ValueError("Some RRHs are missing one or more weekday samples.")
    volume_wide.columns = TRAFFIC_COLUMNS
    volume_wide.index.name = "rrh_id"

    metadata_columns = [
        column for column in (
            "rrh_id",
            "site_id",
            "operator",
            "technology",
            "is_synthetic",
            "territory_id",
            "territory_name",
            "traffic_category",
            "capacity_technology",
            "phy_capacity_max_mbps",
            "phy_capacity_max_mbph",
        )
        if column in assignments.columns
    ]
    metadata = assignments[metadata_columns].copy()
    metadata["rrh_id"] = metadata["rrh_id"].astype(str)
    return metadata.merge(
        volume_wide.reset_index(),
        on="rrh_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )


def build_global_10min_profile(profile_data):
    """Sum per-RRH mean weekday volumes by realistic category and 10-minute slot."""
    category_totals = (
        profile_data.groupby("traffic_category")[list(TRAFFIC_COLUMNS)].sum()
        .reindex(TRAFFIC_CATEGORIES, fill_value=0.0)
    )
    network_total = category_totals.sum(axis=0).rename("Total network")
    result = category_totals.copy()
    result.loc["Total network"] = network_total
    result.index.name = "traffic_category"
    return result.reset_index()


def find_global_peak(global_profile):
    total = global_profile.loc[
        global_profile["traffic_category"] == "Total network",
        list(TRAFFIC_COLUMNS),
    ]
    if len(total) != 1:
        raise ValueError("Global profile must contain one total-network row.")
    values = total.iloc[0].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Global traffic volumes must be finite.")
    peak_index = int(np.argmax(values))
    return peak_index, float(values[peak_index])


def aggregate_pool_traffic(profile_data, assignments):
    required = {"pool_count", "scenario", "rrh_id", "assigned_bbu_pool"}
    missing = required - set(assignments.columns)
    if missing:
        raise ValueError(
            f"Current assignments are missing columns: {sorted(missing)}"
        )
    if assignments[["pool_count", "scenario", "rrh_id"]].isna().any().any():
        raise ValueError("Current assignments contain empty identifiers.")
    if assignments.duplicated(["pool_count", "scenario", "rrh_id"]).any():
        raise ValueError("Current assignments contain duplicate RRH rows.")
    if not assignments["scenario"].isin(SCENARIOS).all():
        raise ValueError("Assignments include an unsupported deployment scenario.")

    expected_ids = set(profile_data["rrh_id"])
    pool_traffic = []
    available_scenarios = [
        name for name in SCENARIOS if name in set(assignments["scenario"])
    ]
    for pool_count in sorted(assignments["pool_count"].astype(int).unique()):
        for scenario_name in available_scenarios:
            selected = assignments.loc[
                (assignments["pool_count"] == pool_count)
                & (assignments["scenario"] == scenario_name)
            ].copy()
            if len(selected) != len(expected_ids) or set(
                selected["rrh_id"].astype(str)
            ) != expected_ids:
                raise ValueError(
                    f"K={pool_count}, {scenario_name} must assign every RRH once."
                )
            if selected["assigned_bbu_pool"].isna().any():
                raise ValueError(
                    f"K={pool_count}, {scenario_name} has an RRH without a BBU."
                )
            selected["rrh_id"] = selected["rrh_id"].astype(str)
            merged = selected.merge(
                profile_data[["rrh_id", *TRAFFIC_COLUMNS]],
                on="rrh_id",
                how="inner",
                validate="one_to_one",
            )
            per_pool = (
                merged.groupby("assigned_bbu_pool", as_index=False)[
                    list(TRAFFIC_COLUMNS)
                ]
                .sum()
            )
            if len(per_pool) != pool_count:
                raise ValueError(
                    f"K={pool_count}, {scenario_name} has "
                    f"{len(per_pool)} active pools, expected {pool_count}."
                )
            per_pool.insert(0, "scenario", scenario_name)
            per_pool.insert(0, "pool_count", pool_count)
            pool_traffic.append(per_pool)
    return pd.concat(pool_traffic, ignore_index=True)


def summarize_traffic_balance(pool_traffic):
    rows = []
    for (pool_count, scenario_name), group in pool_traffic.groupby(
        ["pool_count", "scenario"], sort=True
    ):
        for sample_index, (time, column) in enumerate(
            zip(TIME_LABELS, TRAFFIC_COLUMNS)
        ):
            values = group[column].to_numpy(dtype=float)
            mean = float(values.mean())
            standard_deviation = float(values.std(ddof=0))
            rows.append({
                "pool_count": int(pool_count),
                "scenario": scenario_name,
                "sample_index": sample_index,
                "time": time,
                "active_pool_count": len(values),
                "network_traffic_mb": float(values.sum()),
                "mean_bbu_traffic_mb": mean,
                "std_bbu_traffic_mb": standard_deviation,
                "traffic_cv_pct": (
                    standard_deviation / mean * 100 if mean > 0 else 0.0
                ),
                "max_bbu_traffic_mb": float(values.max()),
                "min_bbu_traffic_mb": float(values.min()),
                "max_to_mean_ratio": float(values.max() / mean) if mean else 0.0,
            })
    return pd.DataFrame(rows)


def plot_global_profile(
    global_profile,
    category_counts,
    peak_index,
    peak_mb,
    output,
):
    hours = np.arange(SAMPLES_PER_DAY) / SAMPLES_PER_HOUR
    peak_time = TIME_LABELS[peak_index]
    figure, axis = plt.subplots(figsize=(13, 6.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    for _, row in global_profile.iterrows():
        category = row["traffic_category"]
        axis.plot(
            hours,
            row[list(TRAFFIC_COLUMNS)].to_numpy(dtype=float) / 1_000_000,
            color=CATEGORY_COLORS[category],
            linewidth=2.8 if category == "Total network" else 1.8,
            linestyle="-" if category == "Total network" else "--",
            label=(
                f"{category} (n={sum(category_counts.values())})"
                if category == "Total network"
                else f"{category} (n={category_counts.get(category, 0)})"
            ),
        )
    peak_tb = peak_mb / 1_000_000
    peak_hour = peak_index / SAMPLES_PER_HOUR
    axis.axvline(peak_hour, color="#c44536", linestyle=":", linewidth=1.5)
    axis.scatter(
        [peak_hour],
        [peak_tb],
        color="#c44536",
        marker="*",
        edgecolor="white",
        linewidth=0.7,
        s=190,
        zorder=5,
    )
    axis.annotate(
        f"Global peak: {peak_time}\n"
        f"{peak_tb:.2f} TB per 10-minute interval",
        (peak_hour, peak_tb),
        xytext=(12, -42),
        textcoords="offset points",
        color="#9b1c1c",
        fontweight="bold",
    )
    tick_indices = np.arange(0, SAMPLES_PER_DAY, 12)
    axis.set_xticks(
        tick_indices / SAMPLES_PER_HOUR,
        [TIME_LABELS[index] for index in tick_indices],
        rotation=45,
    )
    axis.set_xlabel("Time of day (10-minute samples)")
    axis.set_ylabel("Estimated mean weekday traffic volume (TB per 10 minutes)")
    axis.set_title(
        "Network traffic from the realistic RRH traffic-class distribution "
        "(Monday–Friday mean)",
        loc="left",
        fontweight="bold",
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, frameon=True, facecolor="white")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output


def plot_rrh_profiles(profile_data, output):
    required = {
        "rrh_id",
        "capacity_technology",
        "traffic_category",
        *TRAFFIC_COLUMNS,
    }
    missing = required - set(profile_data.columns)
    if missing:
        raise ValueError(
            f"RRH profiles are missing columns: {sorted(missing)}"
        )

    hours = np.arange(SAMPLES_PER_DAY) / SAMPLES_PER_HOUR
    tick_indices = np.arange(0, SAMPLES_PER_DAY, 12)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(15, 8), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")
    plotted_rrh_count = 0

    for technology in TECHNOLOGIES:
        for category in TRAFFIC_CATEGORIES:
            group = profile_data.loc[
                (profile_data["capacity_technology"] == technology)
                & (profile_data["traffic_category"] == category),
                list(TRAFFIC_COLUMNS),
            ]
            values = group.to_numpy(dtype=float) / 1000
            plotted_rrh_count += len(values)
            if len(values):
                axis.plot(
                    hours,
                    values.mean(axis=0),
                    color=PROFILE_COLORS[(technology, category)],
                    linewidth=2.2,
                    label=f"{technology} · {category} (n={len(values)})",
                )

    if plotted_rrh_count != len(profile_data):
        plt.close(figure)
        raise ValueError(
            "Technology/profile groups do not account for every RRH; "
            f"plotted {plotted_rrh_count} of {len(profile_data)}."
        )

    axis.set_title(
        "Mean weekday traffic profile per RRH by technology and traffic category",
        loc="left",
        fontweight="bold",
    )
    axis.set_xticks(
        tick_indices / SAMPLES_PER_HOUR,
        [TIME_LABELS[index] for index in tick_indices],
        rotation=45,
    )
    axis.set_xlabel("Time of day")
    axis.set_ylabel("Mean traffic volume per RRH (GB per 10 minutes)")
    axis.grid(alpha=0.25)
    axis.legend(title="Technology · traffic profile", ncol=2, frameon=False)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return [output]


def plot_traffic_balance_by_sample(balance, peak_index, output):
    peak_position = peak_index / SAMPLES_PER_HOUR
    figure, axes = plt.subplots(
        1,
        len(SCENARIOS),
        figsize=(17, 6),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    for axis, scenario_name in zip(axes, SCENARIOS):
        for color, pool_count in zip(POOL_COUNT_COLORS, POOL_COUNTS):
            rows = balance.loc[
                (balance["scenario"] == scenario_name)
                & (balance["pool_count"] == pool_count)
            ].sort_values("sample_index")
            axis.plot(
                rows["sample_index"] / SAMPLES_PER_HOUR,
                rows["traffic_cv_pct"],
                color=color,
                linewidth=1.7,
                label=f"K={pool_count}",
            )
        axis.axvline(
            peak_position,
            color="#c44536",
            linestyle=":",
            linewidth=1.2,
        )
        axis.set_title(scenario_name, loc="left", fontweight="bold")
        tick_indices = np.arange(0, SAMPLES_PER_DAY, 12)
        axis.set_xlabel("Time of day (10-minute samples)")
        axis.set_xticks(
            tick_indices / SAMPLES_PER_HOUR,
            [TIME_LABELS[index] for index in tick_indices],
            rotation=45,
        )
        axis.grid(alpha=0.25)
        axis.legend(ncol=2, fontsize=8, frameon=True, facecolor="white")
    axes[0].set_ylabel("Traffic coefficient of variation across BBUs (%)")
    figure.suptitle(
        "Traffic balance across BBU pools by 10-minute sample "
        "(lower variation means more balanced traffic)",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output


def plot_pool_traffic_at_peak(pool_traffic, peak_index, output):
    peak_time = TIME_LABELS[peak_index]
    figure, axes = plt.subplots(
        len(POOL_COUNTS),
        len(SCENARIOS),
        figsize=(18, 22),
        sharey="row",
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    scenario_colors = ("#2878b5", "#e38b24")
    traffic_column = TRAFFIC_COLUMNS[peak_index]
    for row_index, pool_count in enumerate(POOL_COUNTS):
        for column_index, (scenario_name, color) in enumerate(
            zip(SCENARIOS, scenario_colors)
        ):
            axis = axes[row_index, column_index]
            selected = (
                pool_traffic.loc[
                (pool_traffic["pool_count"] == pool_count)
                & (pool_traffic["scenario"] == scenario_name)
            ].sort_values("assigned_bbu_pool")
            )
            if len(selected) != pool_count:
                raise ValueError(
                    f"K={pool_count}, {scenario_name} must contain "
                    f"exactly {pool_count} BBU pools."
                )
            values = selected[traffic_column].to_numpy(dtype=float) / 1000
            labels = selected["assigned_bbu_pool"].astype(str).to_list()
            axis.bar(
                np.arange(pool_count),
                values,
                color=color,
                alpha=0.82,
                width=0.82,
            )
            axis.axhline(
                values.mean(),
                color="#222222",
                linestyle=":",
                linewidth=1.1,
            )
            axis.set_xticks(
                np.arange(pool_count),
                labels,
                rotation=90,
                fontsize=6,
            )
            axis.set_title(
                f"K={pool_count} · "
                f"{'Nearest-pool' if scenario_name == SCENARIOS[0] else 'RRH-count balanced'}",
                loc="left",
                fontweight="bold",
            )
            axis.set_xlabel("BBU pool ID")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
        axes[row_index, 0].set_ylabel(
            f"Traffic per pool (GB/10 min)\n{peak_time} weekday mean"
        )
    figure.suptitle(
        f"Mean weekday traffic per BBU pool at the global peak ({peak_time})",
        x=0.04,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.legend(
        handles=[
            Patch(
                facecolor=scenario_colors[0],
                label="Nearest-pool assignment",
            ),
            Patch(
                facecolor=scenario_colors[1],
                label="RRH-count balanced",
            ),
            Line2D(
                [0],
                [0],
                color="#222222",
                linestyle=":",
                label="Mean traffic per pool",
            ),
        ],
        loc="upper right",
        frameon=True,
        facecolor="white",
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output


def run_analysis(
    scenario_file=DEFAULT_SCENARIO_FILE,
    schedule_file=DEFAULT_SCHEDULE_FILE,
    assignment_file=DEFAULT_ASSIGNMENT_FILE,
    output_dir=DEFAULT_OUTPUT_DIR,
    result_dir=DEFAULT_RESULT_DIR,
):
    scenario = pd.read_csv(scenario_file, dtype={"rrh_id": str})
    assignments = pd.read_csv(
        assignment_file,
        dtype={"rrh_id": str, "scenario": str, "assigned_bbu_pool": str},
    )
    if set(assignments["pool_count"].astype(int)) != set(POOL_COUNTS):
        raise ValueError(f"Assignments must include K={list(POOL_COUNTS)}.")
    if set(assignments["scenario"]) != set(SCENARIOS):
        raise ValueError("Assignments must include nearest-pool and RRH-count-balanced cases.")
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
    expected_samples = len(scenario) * 7 * 144
    if generated_samples != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} weekday/weekend samples, "
            f"generated {generated_samples}."
        )
    loads = pd.read_csv(
        raw_load_path,
        dtype={"rrh_id": str, "day_of_week": str, "time": str},
    )
    scenario_metadata = scenario.copy()
    scenario_metadata["site_id"] = scenario_metadata["rrh_id"]
    weekday_profiles = build_mean_weekday_traffic(loads, scenario_metadata)
    profile_data = build_realistic_profile_data(scenario, weekday_profiles)
    global_profile = build_global_10min_profile(profile_data)
    peak_index, peak_mb = find_global_peak(global_profile)
    peak_time = TIME_LABELS[peak_index]
    category_counts = (
        profile_data["traffic_category"].value_counts().reindex(
            TRAFFIC_CATEGORIES,
            fill_value=0,
        ).to_dict()
    )
    pool_traffic = aggregate_pool_traffic(profile_data, assignments)
    balance = summarize_traffic_balance(pool_traffic)
    global_path = result_root / "realistic_weekday_network_traffic_by_10min.csv"
    rrh_path = result_root / "realistic_weekday_traffic_per_rrh_by_10min.csv"
    pool_path = result_root / "bbu_weekday_traffic_by_pool_10min.csv"
    balance_path = result_root / "bbu_traffic_balance_by_10min.csv"
    peak_pool_path = result_root / "bbu_traffic_at_global_peak_10min.csv"
    global_profile.to_csv(global_path, index=False)
    profile_data.to_csv(rrh_path, index=False)
    pool_traffic.to_csv(pool_path, index=False)
    balance.to_csv(balance_path, index=False)
    pool_traffic.assign(
        global_peak_time=peak_time,
        global_peak_traffic_mb=lambda data: data[TRAFFIC_COLUMNS[peak_index]],
    )[[
        "pool_count",
        "scenario",
        "assigned_bbu_pool",
        "global_peak_time",
        "global_peak_traffic_mb",
    ]].to_csv(peak_pool_path, index=False)

    plots = [
        plot_global_profile(
            global_profile,
            category_counts,
            peak_index,
            peak_mb,
            output_root / "realistic_weekday_global_traffic.png",
        ),
    ]
    plots.extend(
        plot_rrh_profiles(
            profile_data,
            output_root / "weekday_traffic_curve_per_rrh.png",
        )
    )
    plots.extend([
        plot_traffic_balance_by_sample(
            balance,
            peak_index,
            output_root / "bbu_traffic_balance_cv_by_10min.png",
        ),
        plot_pool_traffic_at_peak(
            pool_traffic,
            peak_index,
            output_root / "bbu_traffic_per_pool_at_global_peak_bar_chart.png",
        ),
    ])
    print(
        f"Realistic RRH distribution: "
        f"{', '.join(f'{name}={category_counts[name]}' for name in TRAFFIC_CATEGORIES)}"
    )
    print(
        f"Mean weekday global peak: {peak_time}, "
        f"{peak_mb / 1_000_000:.3f} TB per 10-minute interval"
    )
    print(f"Network profile: {global_path.resolve()}")
    print(f"Capacity-scaled traffic samples: {raw_load_path.resolve()}")
    print(f"Per-RRH profiles: {rrh_path.resolve()}")
    print(f"Per-pool 10-minute traffic: {pool_path.resolve()}")
    print(f"Traffic balance metrics: {balance_path.resolve()}")
    print(f"Peak 10-minute per-pool traffic: {peak_pool_path.resolve()}")
    for path in plots:
        print(f"Figure: {path.resolve()}")
    return {
        "peak_index": peak_index,
        "peak_time": peak_time,
        "peak_traffic_mb": peak_mb,
        "category_counts": category_counts,
        "global_profile": global_profile,
        "pool_traffic": pool_traffic,
        "balance": balance,
        "plots": plots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO_FILE)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE_FILE)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENT_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    args = parser.parse_args()
    run_analysis(
        scenario_file=args.scenario,
        schedule_file=args.schedule,
        assignment_file=args.assignments,
        output_dir=args.output_dir,
        result_dir=args.result_dir,
    )


if __name__ == "__main__":
    main()
