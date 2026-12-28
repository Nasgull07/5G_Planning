#!/usr/bin/env python3
"""Generate K=35 comparison figures for the BBU relocation experiment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


BASE_DIR = Path(__file__).resolve().parents[4]
EXPERIMENT_DIR = (
    BASE_DIR / "traffic_balancing" / "experiments" / "bbu_relocation"
)
AREA_RESULTS_DIR = (
    BASE_DIR / "traffic_balancing" / "results" / "area_split_load_balancing"
)
RELOCATION_RESULTS_DIR = EXPERIMENT_DIR / "results"
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"
POOL_COUNT = 35
PEAK_TIME = "21:20"
TRAFFIC_SCENARIO = "Area split, traffic balanced"

BASELINE_SCENARIOS = (
    ("Nearest-pool", "Area split, nearest-pool assignment", "#2878b5"),
    ("RRH-count balanced", "Area split, RRH-count balanced", "#e38b24"),
    ("Traffic balanced (fixed)", TRAFFIC_SCENARIO, "#2a9d68"),
)
RELOCATED_NAME = "Traffic balanced (relocated)"
RELOCATED_COLOR = "#8c5bb7"


def _read_solutions():
    baseline_path = AREA_RESULTS_DIR / "rrh_assignments_area_split_comparison.csv"
    baseline_data = pd.read_csv(
        baseline_path,
        dtype={"rrh_id": str, "assigned_bbu_pool": str},
    )
    baseline_data = baseline_data.loc[
        baseline_data["pool_count"].astype(int).eq(POOL_COUNT)
    ].copy()

    traffic_rows = baseline_data.loc[
        baseline_data["scenario"].eq(TRAFFIC_SCENARIO)
    ].copy()
    if traffic_rows["traffic_load_mbph"].isna().any():
        raise ValueError("The fixed traffic-balanced assignments lack peak loads.")
    if traffic_rows["rrh_id"].duplicated().any():
        raise ValueError("Peak traffic must have exactly one row per RRH.")
    peak_loads = traffic_rows.set_index("rrh_id")["traffic_load_mbph"]

    solutions = []
    for label, scenario, color in BASELINE_SCENARIOS:
        rows = baseline_data.loc[baseline_data["scenario"].eq(scenario)].copy()
        rows["traffic_load_mbph"] = rows["rrh_id"].map(peak_loads)
        solutions.append((label, rows, color))

    relocated_path = RELOCATION_RESULTS_DIR / "relocated_rrh_assignments_k35.csv"
    relocated = pd.read_csv(
        relocated_path,
        dtype={"rrh_id": str, "assigned_bbu_pool": str},
    )
    if relocated["traffic_load_mbph"].isna().any():
        raise ValueError("Relocated assignments lack peak traffic loads.")
    relocated_loads = relocated.set_index("rrh_id")["traffic_load_mbph"]
    if not peak_loads.sort_index().index.equals(relocated_loads.sort_index().index):
        raise ValueError("Baseline and relocated solutions cover different RRHs.")
    if not np.allclose(
        peak_loads.sort_index().to_numpy(dtype=float),
        relocated_loads.sort_index().to_numpy(dtype=float),
    ):
        raise ValueError("Baseline and relocated peak traffic values differ.")
    solutions.append((RELOCATED_NAME, relocated, RELOCATED_COLOR))

    expected_rrhs = set(peak_loads.index)
    for label, rows, _ in solutions:
        rows["rrh_id"] = rows["rrh_id"].astype(str)
        if (
            len(rows) != len(expected_rrhs)
            or rows["rrh_id"].duplicated().any()
            or set(rows["rrh_id"]) != expected_rrhs
        ):
            raise ValueError(f"{label} must assign every RRH exactly once.")
        if rows[["assigned_distance_km", "distance_limit_km"]].isna().any().any():
            raise ValueError(f"{label} has missing assignment distances or limits.")
        if (
            rows["assigned_distance_km"]
            > rows["distance_limit_km"] + 1e-9
        ).any():
            raise ValueError(f"{label} violates an area-specific distance limit.")
        if rows["traffic_load_mbph"].isna().any():
            raise ValueError(f"{label} has missing peak traffic values.")

    pool_ids = sorted(
        {
            str(pool_id)
            for _, rows, _ in solutions
            for pool_id in rows["assigned_bbu_pool"].unique()
        },
        key=lambda pool_id: int(pool_id.split("_")[-1]),
    )
    if len(pool_ids) != POOL_COUNT:
        raise ValueError(f"Expected {POOL_COUNT} distinct pools, found {len(pool_ids)}.")
    return solutions, pool_ids


def _summarize_solutions(solutions, pool_ids):
    summary_rows = []
    pool_rows = []
    for label, assignments, _ in solutions:
        pool_loads = (
            assignments.groupby("assigned_bbu_pool")["traffic_load_mbph"]
            .sum()
            .reindex(pool_ids, fill_value=0.0)
            / 6000.0
        )
        pool_counts = (
            assignments.groupby("assigned_bbu_pool")
            .size()
            .reindex(pool_ids, fill_value=0)
        )
        mean_load = float(pool_loads.mean())
        max_pool = str(pool_loads.idxmax())
        distances = assignments["assigned_distance_km"].to_numpy(dtype=float)

        summary_rows.append({
            "algorithm": label,
            "pool_count": POOL_COUNT,
            "rrh_count": int(len(assignments)),
            "peak_time": PEAK_TIME,
            "mean_distance_km": float(np.mean(distances)),
            "median_distance_km": float(np.median(distances)),
            "p95_distance_km": float(np.quantile(distances, 0.95)),
            "max_distance_km": float(np.max(distances)),
            "mean_rrhs_per_pool": float(pool_counts.mean()),
            "std_rrhs_per_pool": float(pool_counts.std(ddof=0)),
            "min_rrhs_per_pool": int(pool_counts.min()),
            "max_rrhs_per_pool": int(pool_counts.max()),
            "rrh_count_range": int(pool_counts.max() - pool_counts.min()),
            "mean_pool_traffic_gb_per_10min": mean_load,
            "traffic_cv_pct": float(pool_loads.std(ddof=0) / mean_load * 100),
            "max_pool_traffic_gb_per_10min": float(pool_loads.loc[max_pool]),
            "max_pool_id": max_pool,
            "max_to_mean_traffic_ratio": float(pool_loads.loc[max_pool] / mean_load),
        })
        for pool_id in pool_ids:
            pool_rows.append({
                "algorithm": label,
                "bbu_pool": pool_id,
                "rrh_count": int(pool_counts.loc[pool_id]),
                "traffic_gb_per_10min": float(pool_loads.loc[pool_id]),
            })

    summary = pd.DataFrame(summary_rows)
    totals = summary["mean_pool_traffic_gb_per_10min"] * POOL_COUNT
    if not np.allclose(totals, totals.iloc[0], rtol=0, atol=1e-8):
        raise ValueError("Compared algorithms do not carry the same total peak traffic.")
    return summary, pd.DataFrame(pool_rows)


def _save_figure(figure, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _plot_tradeoffs(summary, output_path):
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")

    for row in summary.itertuples(index=False):
        color = dict(
            (label, color)
            for label, _, color in BASELINE_SCENARIOS
        ).get(row.algorithm, RELOCATED_COLOR)
        axes[0].scatter(
            row.mean_distance_km,
            row.traffic_cv_pct,
            s=90,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        axes[0].annotate(
            f"{row.algorithm}\n"
            f"RRH σ={row.std_rrhs_per_pool:.2f}; "
            f"max/mean={row.max_to_mean_traffic_ratio:.2f}x",
            (row.mean_distance_km, row.traffic_cv_pct),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            color="#252525",
        )
        axes[1].scatter(
            row.mean_distance_km,
            row.std_rrhs_per_pool,
            s=90,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        axes[1].annotate(
            f"{row.algorithm}\ntraffic CV={row.traffic_cv_pct:.1f}%",
            (row.mean_distance_km, row.std_rrhs_per_pool),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            color="#252525",
        )

    axes[0].set_xlabel("Mean RRH-to-BBU distance (km)")
    axes[0].set_ylabel("Traffic load CV across pools (%)")
    axes[0].set_title("Distance vs. traffic balance", loc="left", fontweight="bold")
    axes[1].set_xlabel("Mean RRH-to-BBU distance (km)")
    axes[1].set_ylabel("RRH-count standard deviation per pool")
    axes[1].set_title("Distance vs. RRH-count balance", loc="left", fontweight="bold")
    for axis in axes:
        axis.grid(alpha=0.24)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        f"K={POOL_COUNT} · 500 RRHs · network peak {PEAK_TIME}",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(figure, output_path)


def _plot_pool_comparison(pool_data, pool_ids, output_path):
    labels = [label for label, _, _ in BASELINE_SCENARIOS] + [RELOCATED_NAME]
    colors = [color for _, _, color in BASELINE_SCENARIOS] + [RELOCATED_COLOR]
    positions = np.arange(len(pool_ids))
    width = 0.19
    figure, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
    figure.patch.set_facecolor("#fbfbf8")

    for index, (label, color) in enumerate(zip(labels, colors)):
        rows = pool_data.loc[pool_data["algorithm"].eq(label)].set_index("bbu_pool")
        offset = (index - (len(labels) - 1) / 2) * width
        axes[0].bar(
            positions + offset,
            rows.reindex(pool_ids)["traffic_gb_per_10min"] * 0.006,
            width,
            label=label,
            color=color,
        )
        axes[1].bar(
            positions + offset,
            rows.reindex(pool_ids)["rrh_count"],
            width,
            label=label,
            color=color,
        )

    traffic_mean = float(
        pool_data.loc[
            pool_data["algorithm"].eq(labels[0]), "traffic_gb_per_10min"
        ].mean()
        * 0.006
    )
    rrh_mean = float(
        pool_data.loc[pool_data["algorithm"].eq(labels[0]), "rrh_count"].mean()
    )
    axes[0].axhline(
        traffic_mean,
        color="#333333",
        linestyle="--",
        linewidth=1.1,
        label=f"Network mean: {traffic_mean:.2f} million MB/h",
    )
    axes[1].axhline(
        rrh_mean,
        color="#333333",
        linestyle="--",
        linewidth=1.1,
        label=f"Mean: {rrh_mean:.1f} RRHs",
    )
    axes[0].set_ylabel("Peak traffic load (million MB/h)")
    axes[0].set_title("Traffic assigned to each pool", loc="left", fontweight="bold")
    axes[1].set_ylabel("Assigned RRHs per pool")
    axes[1].set_title("RRH count per pool", loc="left", fontweight="bold")
    axes[1].set_xlabel("BBU pool")
    axes[1].set_xticks(positions, pool_ids, rotation=90, fontsize=7)
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    figure.suptitle(
        f"Per-pool comparison · K={POOL_COUNT} · peak {PEAK_TIME}",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(figure, output_path)


def _plot_sorted_pool_lines(pool_data, summary, output_path):
    labels = [label for label, _, _ in BASELINE_SCENARIOS] + [RELOCATED_NAME]
    colors = [color for _, _, color in BASELINE_SCENARIOS] + [RELOCATED_COLOR]
    ranks = np.arange(1, POOL_COUNT + 1)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9),
        sharex=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")

    for label, color in zip(labels, colors):
        rows = pool_data.loc[pool_data["algorithm"].eq(label)]

        traffic = np.sort(
            rows["traffic_gb_per_10min"].to_numpy(dtype=float)[::-1]
        )[:: -1] * 0.006
        rrh_count = np.sort(
            rows["rrh_count"].to_numpy(dtype=int)[::-1]
        )[:: -1]

        metrics = summary.loc[summary["algorithm"].eq(label)].iloc[0]
        axes[0].plot(
            ranks,
            traffic,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3.5,
            label=f"{label} (CV {metrics['traffic_cv_pct']:.1f}%)",
        )
        axes[1].plot(
            ranks,
            rrh_count,
            color=color,
            linewidth=2,
            marker="o",
            markersize=3,
            label=label,
        )

    traffic_mean = float(
        pool_data.loc[
            pool_data["algorithm"].eq(labels[0]), "traffic_gb_per_10min"
        ].mean()
        * 0.006
    )
    rrh_mean = float(
        pool_data.loc[
            pool_data["algorithm"].eq(labels[0]), "rrh_count"
        ].mean()
    )
    axes[0].axhline(
        traffic_mean,
        color="#333333",
        linestyle="--",
        linewidth=1,
        label=f"Network mean: {traffic_mean:.2f}",
    )
    axes[1].axhline(
        rrh_mean,
        color="#333333",
        linestyle="--",
        linewidth=1,
        label=f"Mean: {rrh_mean:.1f} RRHs",
    )

    axes[0].set_ylabel("Peak traffic load (million MB/h)")
    axes[0].set_title(
        "Traffic balance: pools sorted from highest to lowest load",
        loc="left",
        fontweight="bold",
    )
    axes[1].set_ylabel("Assigned RRHs per pool")
    axes[1].set_title(
        "RRH-count distribution: pools sorted from highest to lowest",
        loc="left",
        fontweight="bold",
    )
    axes[1].set_xlabel("Pool rank (35 = lowest)")
    axes[1].set_xticks(ranks)

    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=2, fontsize=8.5, frameon=False)
    axes[1].legend(ncol=2, fontsize=8.5, frameon=False)

    figure.suptitle(
        f"Sorted per-pool comparison · K={POOL_COUNT} · peak {PEAK_TIME}",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    return _save_figure(figure, output_path)


def _plot_distance_cdf(solutions, summary, output_path):
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")

    for label, assignments, color in solutions:
        distances = np.sort(assignments["assigned_distance_km"].to_numpy(dtype=float))
        cumulative = np.arange(1, len(distances) + 1) / len(distances)
        metrics = summary.loc[summary["algorithm"].eq(label)].iloc[0]
        axis.step(
            distances,
            cumulative,
            where="post",
            color=color,
            linewidth=2,
            label=(
                f"{label} (mean {metrics['mean_distance_km']:.2f} km, "
                f"P95 {metrics['p95_distance_km']:.2f} km)"
            ),
        )

    axis.set_xlabel("Assigned RRH-to-BBU distance (km)")
    axis.set_ylabel("Fraction of RRHs at or below distance")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0, 1.02)
    axis.set_xlim(left=0)
    axis.grid(alpha=0.24)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(
        f"Distance distribution · K={POOL_COUNT} · peak {PEAK_TIME}",
        loc="left",
        fontweight="bold",
    )
    axis.legend(frameon=False, fontsize=9, loc="lower right")
    axis.text(
        0.01,
        -0.18,
        "Each RRH is checked against its own area-specific distance limit (2 km or 5 km).",
        transform=axis.transAxes,
        fontsize=8,
        color="#555555",
    )
    return _save_figure(figure, output_path)


def generate_comparison_figures():
    solutions, pool_ids = _read_solutions()
    summary, pool_data = _summarize_solutions(solutions, pool_ids)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RELOCATION_RESULTS_DIR / "algorithm_comparison_metrics_k35.csv"
    summary.to_csv(summary_path, index=False)

    outputs = [
        _plot_tradeoffs(summary, OUTPUT_DIR / "algorithm_tradeoffs_k35.png"),
        _plot_pool_comparison(
            pool_data,
            pool_ids,
            OUTPUT_DIR / "per_pool_algorithm_comparison_k35.png",
        ),
        _plot_sorted_pool_lines(
            pool_data,
            summary,
            OUTPUT_DIR / "sorted_per_pool_algorithm_comparison_k35.png",
        ),
        _plot_distance_cdf(
            solutions,
            summary,
            OUTPUT_DIR / "distance_distribution_by_algorithm_k35.png",
        ),
    ]
    return summary_path, outputs, summary


def main():
    summary_path, outputs, summary = generate_comparison_figures()
    print(f"Metrics: {summary_path}")
    for output in outputs:
        print(f"Figure: {output}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
