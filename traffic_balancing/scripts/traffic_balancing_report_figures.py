#!/usr/bin/env python3
"""Generate report figures for the traffic-load balancing analysis."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .analyze_realistic_weekday_traffic import (
        POOL_COUNTS,
        SCENARIOS,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
    )
    from .balance_area_split_traffic import (
        DISTANCE_ONLY,
        RRH_COUNT_BALANCED,
        TRAFFIC_BALANCED,
        build_area_constrained_records,
    )
    from .balance_traffic import assign_rrhs, refine_traffic_assignment
    from .generate_rrh_traffic_load import (
        CATEGORY_PROFILES,
        DAYS,
        read_schedule,
    )
else:
    from analyze_realistic_weekday_traffic import (
        POOL_COUNTS,
        SCENARIOS,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
    )
    from balance_area_split_traffic import (
        DISTANCE_ONLY,
        RRH_COUNT_BALANCED,
        TRAFFIC_BALANCED,
        build_area_constrained_records,
    )
    from balance_traffic import assign_rrhs, refine_traffic_assignment
    from generate_rrh_traffic_load import (
        CATEGORY_PROFILES,
        DAYS,
        read_schedule,
    )


BASE_DIR = Path(__file__).resolve().parents[2]
REFERENCE_POOL_COUNT = 35
DEFAULT_SCENARIO_FILE = (
    BASE_DIR / "_shared" / "data" / "processed" / "scenario_sites.csv"
)
DEFAULT_SCHEDULE_FILE = (
    BASE_DIR / "_shared" / "data" / "input" / "traffic_schedule.csv"
)
DEFAULT_DEPLOYMENT_DIR = (
    BASE_DIR / "bbu_deployment" / "results" / "area_load_balance_comparison"
)
DEFAULT_PROFILE_FILE = (
    BASE_DIR
    / "traffic_balancing"
    / "results"
    / "realistic_weekday_traffic"
    / "realistic_weekday_traffic_per_rrh_by_10min.csv"
)
DEFAULT_ASSIGNMENT_FILE = (
    BASE_DIR
    / "traffic_balancing"
    / "results"
    / "area_split_load_balancing"
    / "rrh_assignments_area_split_comparison.csv"
)
DEFAULT_SUMMARY_FILE = (
    BASE_DIR
    / "traffic_balancing"
    / "results"
    / "area_split_load_balancing"
    / "area_split_traffic_balance_summary.csv"
)
DEFAULT_OUTPUT_DIR = (
    BASE_DIR
    / "traffic_balancing"
    / "outputs"
    / "area_split_load_balancing"
)
DEFAULT_RESULT_DIR = (
    BASE_DIR
    / "traffic_balancing"
    / "results"
    / "area_split_load_balancing"
)
STRATEGY_COLORS = {
    DISTANCE_ONLY: "#2878b5",
    RRH_COUNT_BALANCED: "#e38b24",
    TRAFFIC_BALANCED: "#2a9d68",
}
PROFILE_COLORS = {
    "All residential": "#d55e00",
    "All office": "#0072b2",
    "Realistic mix": "#2a9d68",
}
REPORT_TIMES = ("08:00", "15:00", "21:00")
SENSITIVITY_TIMES = ("08:00", "13:50", "15:00", "21:00")
WEEKDAY_SHORT_NAMES = tuple(day[0] for day in DAYS[:5])


def _read_assignments(assignments, pool_count, scenario):
    selected = assignments.loc[
        (assignments["pool_count"].astype(int) == pool_count)
        & (assignments["scenario"] == scenario)
    ].copy()
    if (
        selected.empty
        or selected["rrh_id"].isna().any()
        or selected["assigned_bbu_pool"].isna().any()
        or selected["rrh_id"].duplicated().any()
    ):
        raise ValueError(f"Expected one assignment per RRH for {scenario}.")
    selected["rrh_id"] = selected["rrh_id"].astype(str)
    selected["assigned_bbu_pool"] = selected["assigned_bbu_pool"].astype(str)
    return selected


def _build_profiles(scenario_sites, profile_data, schedule_file):
    scenario = scenario_sites.copy()
    scenario["rrh_id"] = scenario["rrh_id"].astype(str)
    scenario = scenario.set_index("rrh_id")
    profile_data = profile_data.copy()
    profile_data["rrh_id"] = profile_data["rrh_id"].astype(str)
    profile_data = profile_data.set_index("rrh_id").reindex(scenario.index)
    if profile_data.index.has_duplicates or profile_data[list(TRAFFIC_COLUMNS)].isna().any().any():
        raise ValueError("Traffic profiles must contain every scenario RRH once.")

    capacities = pd.to_numeric(
        scenario["phy_capacity_max_mbph"], errors="raise"
    ).to_numpy(dtype=float)
    profiles = {
        "Realistic mix": profile_data[list(TRAFFIC_COLUMNS)].to_numpy(dtype=float)
    }

    schedule = read_schedule(
        schedule_file,
        assume_first_sample_at_midnight=True,
    )
    for label, category in (
        ("All residential", "Residential"),
        ("All office", "Office"),
    ):
        schedule_profile = CATEGORY_PROFILES[category]
        weekday_profiles = np.array([
            [
                float(sample[f"thp_{day}_xu17_{schedule_profile}"])
                for sample in schedule
            ]
            for day in WEEKDAY_SHORT_NAMES
        ])
        mean_normalized_profile = weekday_profiles.mean(axis=0)
        profiles[label] = (
            capacities[:, np.newaxis]
            * mean_normalized_profile[np.newaxis, :]
            / 6
        )

    return profiles, scenario.index.astype(str).to_list()


def _pool_loads(assignment, profile, rrh_ids, pool_ids, sample_index):
    volumes = pd.Series(
        profile[:, sample_index],
        index=rrh_ids,
        dtype=float,
    )
    rows = assignment[["rrh_id", "assigned_bbu_pool"]].copy()
    rows["traffic_mb_per_10min"] = rows["rrh_id"].map(volumes)
    if rows["traffic_mb_per_10min"].isna().any():
        raise ValueError("An assignment RRH has no traffic-profile value.")
    loads = rows.groupby("assigned_bbu_pool")["traffic_mb_per_10min"].sum()
    loads = loads.reindex(pool_ids, fill_value=0.0)
    if len(loads) != len(pool_ids):
        raise ValueError("Pool load data does not match the deployed pools.")
    return loads


def _save_figure(figure, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_file


def _plot_baseline_snapshot(assignment, profile, rrh_ids, pool_ids, time, output):
    sample_index = TIME_LABELS.index(time)
    loads = _pool_loads(
        assignment, profile, rrh_ids, pool_ids, sample_index
    ) * 6
    figure, axis = plt.subplots(figsize=(16, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.bar(
        np.arange(len(loads)),
        loads.to_numpy(),
        color=STRATEGY_COLORS[DISTANCE_ONLY],
    )
    axis.set_xticks(
        np.arange(len(loads)),
        loads.index,
        rotation=90,
        fontsize=7,
    )
    axis.axhline(loads.mean(), color="#333333", linestyle="--", linewidth=1.2)
    axis.set_xlabel("BBU pool identifier")
    axis.set_ylabel("Mean weekday traffic load (MB/h)")
    axis.set_title(
        f"Pre-optimization load by BBU pool · K={REFERENCE_POOL_COUNT} · {time}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    return _save_figure(figure, output), loads


def _plot_profile_comparison(assignments_by_profile, profiles, rrh_ids, pool_ids,
                             peak_index, title, output):
    profile_names = ("All residential", "All office", "Realistic mix")
    figure, axis = plt.subplots(figsize=(18, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    x = np.arange(len(pool_ids))
    width = 0.24
    rows = []
    for offset, profile_name in enumerate(profile_names):
        assignment = assignments_by_profile[profile_name]
        loads = _pool_loads(
            assignment,
            profiles[profile_name],
            rrh_ids,
            pool_ids,
            peak_index,
        )
        axis.bar(
            x + (offset - 1) * width,
            loads.to_numpy() * 6,
            width,
            color=PROFILE_COLORS[profile_name],
            label=profile_name,
        )
        counts = assignment.groupby("assigned_bbu_pool").size().reindex(
            pool_ids, fill_value=0
        )
        for pool_id, load in loads.items():
            rows.append({
                "profile": profile_name,
                "assigned_bbu_pool": pool_id,
                "rrh_count": int(counts.loc[pool_id]),
                "traffic_mbph": float(load * 6),
            })
    axis.set_xticks(x, pool_ids, rotation=90, fontsize=7)
    axis.set_xlabel("BBU pool identifier")
    axis.set_ylabel("Mean weekday traffic load at peak (MB/h)")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(ncol=3, frameon=True, facecolor="white")
    return _save_figure(figure, output), pd.DataFrame(rows)


def _run_traffic_assignment(records, profile, rrh_ids, sample_index):
    load_map = dict(zip(rrh_ids, profile[:, sample_index] * 6))
    assignment = assign_rrhs(records, load_map, method="traffic")
    assignment, _ = refine_traffic_assignment(records, load_map, assignment)
    return assignment.rename(columns={
        "bbu_pool_id": "assigned_bbu_pool",
        "distance_km": "assigned_distance_km",
    })


def _plot_hour_sensitivity(records, profiles, rrh_ids, peak_assignment,
                           peak_time, output, result_file):
    peak_map = peak_assignment.set_index("rrh_id")["assigned_bbu_pool"].to_dict()
    rows = []
    sensitivity_times = tuple(dict.fromkeys((*SENSITIVITY_TIMES, peak_time)))
    for time in sensitivity_times:
        sample_index = TIME_LABELS.index(time)
        if time == peak_time:
            assignment_map = peak_map
        else:
            assignment = _run_traffic_assignment(
                records,
                profiles["Realistic mix"],
                rrh_ids,
                sample_index,
            )
            assignment_map = assignment.set_index("rrh_id")[
                "assigned_bbu_pool"
            ].astype(str).to_dict()
        changed = sum(
            assignment_map[rrh_id] != peak_map[rrh_id]
            for rrh_id in peak_map
        )
        rows.append({
            "time": time,
            "reference_peak_time": peak_time,
            "pool_count": REFERENCE_POOL_COUNT,
            "rrhs_changed_from_peak": changed,
            "rrhs_changed_pct": changed / len(peak_map) * 100,
        })

    result = pd.DataFrame(rows)
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    bars = axis.bar(
        result["time"],
        result["rrhs_changed_from_peak"],
        color="#7056a8",
    )
    for bar, percentage in zip(bars, result["rrhs_changed_pct"]):
        axis.annotate(
            f"{percentage:.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axis.set_xlabel("Hypothetical assignment optimization time")
    axis.set_ylabel(f"RRHs assigned to a different BBU than at {peak_time}")
    axis.set_title(
        f"Time sensitivity of the traffic assignment · K={REFERENCE_POOL_COUNT}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    _save_figure(figure, output)
    result.to_csv(result_file, index=False)
    return result


def _plot_distance_bins(assignments, output):
    strategies = (DISTANCE_ONLY, TRAFFIC_BALANCED, RRH_COUNT_BALANCED)
    labels = ("Distance only", "Traffic-balanced", "RRH-count-balanced")
    edges = [0, 1, 2, 3, 4, 5.000001]
    bins = ("0–1", "1–2", "2–3", "3–4", "4–5 km")
    selected = assignments.loc[
        assignments["pool_count"].astype(int) == REFERENCE_POOL_COUNT
    ]
    figure, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    x = np.arange(len(bins))
    width = 0.24
    rows = []
    for index, (strategy, label) in enumerate(zip(strategies, labels)):
        distances = pd.to_numeric(
            selected.loc[selected["scenario"] == strategy, "assigned_distance_km"],
            errors="raise",
        )
        counts = pd.cut(
            distances,
            bins=edges,
            labels=bins,
            right=False,
            include_lowest=True,
        ).value_counts().reindex(bins, fill_value=0)
        axis.bar(
            x + (index - 1) * width,
            counts.to_numpy(),
            width,
            color=STRATEGY_COLORS[strategy],
            label=label,
        )
        rows.extend({
            "scenario": strategy,
            "distance_bin_km": distance_bin,
            "rrh_count": int(count),
        } for distance_bin, count in counts.items())
    axis.set_xticks(x, bins)
    axis.set_xlabel("Assigned RRH-to-BBU distance")
    axis.set_ylabel("Number of RRHs")
    axis.set_title(
        f"Assigned RRHs by distance interval · K={REFERENCE_POOL_COUNT}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(frameon=True, facecolor="white")
    return _save_figure(figure, output), pd.DataFrame(rows)


def _plot_peak_cv(summary, peak_time, output):
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    for scenario in SCENARIOS + (TRAFFIC_BALANCED,):
        selected = summary.loc[summary["scenario"] == scenario].sort_values(
            "pool_count"
        )
        if selected.empty:
            continue
        axis.plot(
            selected["pool_count"],
            selected["peak_traffic_cv_pct"],
            marker="o",
            linewidth=2,
            color=STRATEGY_COLORS[scenario],
            label=scenario,
        )
    axis.set_xticks(POOL_COUNTS)
    axis.set_xlabel("Number of BBU pools (K)")
    axis.set_ylabel(f"Traffic CV across pools at {peak_time} (%)")
    axis.set_title(
        "Peak traffic balance across the tested BBU counts",
        loc="left",
        fontweight="bold",
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=True, facecolor="white")
    return _save_figure(figure, output)


def generate_report_figures():
    scenario_sites = pd.read_csv(DEFAULT_SCENARIO_FILE, dtype={"rrh_id": str})
    profile_data = pd.read_csv(DEFAULT_PROFILE_FILE, dtype={"rrh_id": str})
    assignments = pd.read_csv(DEFAULT_ASSIGNMENT_FILE, dtype={"rrh_id": str})
    summary = pd.read_csv(DEFAULT_SUMMARY_FILE)
    profiles, rrh_ids = _build_profiles(
        scenario_sites,
        profile_data,
        DEFAULT_SCHEDULE_FILE,
    )

    actual_profile = profiles["Realistic mix"]
    peak_index = int(np.argmax(actual_profile.sum(axis=0)))
    peak_time = TIME_LABELS[peak_index]

    pool_count = REFERENCE_POOL_COUNT
    distance_assignment = _read_assignments(assignments, pool_count, DISTANCE_ONLY)
    traffic_assignment = _read_assignments(assignments, pool_count, TRAFFIC_BALANCED)
    pool_ids = sorted(distance_assignment["assigned_bbu_pool"].unique())

    snapshot_rows = []
    report_times = tuple(dict.fromkeys((*REPORT_TIMES, peak_time)))
    for time in report_times:
        output, loads = _plot_baseline_snapshot(
            distance_assignment,
            actual_profile,
            rrh_ids,
            pool_ids,
            time,
            DEFAULT_OUTPUT_DIR / f"baseline_pool_load_k35_{time.replace(':', '')}.png",
        )
        snapshot_rows.extend({
            "time": time,
            "assigned_bbu_pool": pool_id,
            "traffic_mbph": float(value * 6),
        } for pool_id, value in loads.items())
        print(f"Saved {output}")

    baseline_by_profile = {
        profile_name: distance_assignment
        for profile_name in PROFILE_COLORS
    }
    traffic_by_profile = {"Realistic mix": traffic_assignment}
    balanced_assignment_file = (
        DEFAULT_DEPLOYMENT_DIR
        / f"rrh_assignments_rrh_count_balanced_k{pool_count}.csv"
    )
    balanced_pool_file = (
        DEFAULT_DEPLOYMENT_DIR
        / f"bbu_rrh_counts_rrh_count_balanced_k{pool_count}.csv"
    )
    balanced_raw = pd.read_csv(balanced_assignment_file, dtype={"rrh_id": str})
    balanced_pools = pd.read_csv(balanced_pool_file, dtype={"bbu_pool": str})
    records = build_area_constrained_records(
        balanced_raw,
        balanced_pools,
        scenario_sites,
    )
    for profile_name in ("All residential", "All office"):
        traffic_by_profile[profile_name] = _run_traffic_assignment(
            records,
            profiles[profile_name],
            rrh_ids,
            peak_index,
        )

    base_output = DEFAULT_OUTPUT_DIR
    baseline_figure, baseline_metrics = _plot_profile_comparison(
        baseline_by_profile,
        profiles,
        rrh_ids,
        pool_ids,
        peak_index,
        f"Peak-load profiles before load balancing · distance-only · "
        f"K={pool_count} · {peak_time}",
        base_output / "baseline_peak_load_profile_mix_k35.png",
    )
    balanced_figure, balanced_metrics = _plot_profile_comparison(
        traffic_by_profile,
        profiles,
        rrh_ids,
        balanced_pools["bbu_pool"].astype(str).to_list(),
        peak_index,
        f"Traffic-balanced pool loads under each profile · "
        f"K={pool_count} · {peak_time}",
        base_output / "traffic_balanced_peak_profile_mix_k35.png",
    )
    print(f"Saved {baseline_figure}")
    print(f"Saved {balanced_figure}")

    _plot_hour_sensitivity(
        records,
        profiles,
        rrh_ids,
        traffic_assignment,
        peak_time,
        base_output / "traffic_assignment_hour_sensitivity_k35.png",
        DEFAULT_RESULT_DIR / "traffic_assignment_hour_sensitivity_k35.csv",
    )
    distance_figure, distance_bins = _plot_distance_bins(
        assignments,
        base_output / "assigned_distance_bins_k35.png",
    )
    cv_figure = _plot_peak_cv(
        summary,
        peak_time,
        base_output / "peak_traffic_cv_by_pool_count.png",
    )

    pd.DataFrame(snapshot_rows).to_csv(
        DEFAULT_RESULT_DIR / "baseline_pool_loads_selected_times_k35.csv",
        index=False,
    )
    pd.concat(
        [
            baseline_metrics.assign(assignment_method="Distance only"),
            balanced_metrics.assign(assignment_method="Traffic balanced"),
        ],
        ignore_index=True,
    ).to_csv(
        DEFAULT_RESULT_DIR / "profile_mix_pool_loads_k35.csv",
        index=False,
    )
    distance_bins.to_csv(
        DEFAULT_RESULT_DIR / "assigned_distance_bins_k35.csv",
        index=False,
    )
    print(f"Saved {distance_figure}")
    print(f"Saved {cv_figure}")
    print(f"Reference case: K={pool_count}; realistic weekday peak: {peak_time}.")


if __name__ == "__main__":
    generate_report_figures()
