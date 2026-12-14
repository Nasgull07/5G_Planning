#!/usr/bin/env python3
"""Visualiza el aplanamiento de curvas incluyendo --relocate-for-mg (K=35)."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MG_DIR = Path("traffic_balancing/results/multiplexing_gain")
RRH_PROFILES_FILE = Path(
    "traffic_balancing/results/realistic_weekday_traffic/realistic_weekday_traffic_per_rrh_by_10min.csv"
)
OUTPUT_FILE = Path("traffic_balancing/outputs/multiplexing_gain/pool_profile_flattening_relocated_k35.png")

RELOC_STYLES = {
    "Area split, traffic balanced": ("Fixed, traffic balanced", "#2a9d68", "--", 1.5),
    "Area split, multiplexing gain balanced": ("Fixed, MG balanced", "#8e44ad", "--", 1.6),
    "Relocated, traffic balanced": ("Relocated, traffic balanced", "#16a085", "--", 1.6),
    "Relocated, multiplexing gain balanced": ("Relocated, MG balanced", "#c0392b", "-.", 1.9),
    "Relocated (MG-optimized), multiplexing gain balanced": ("Relocated (MG-optimized)", "#7d3c98", "-", 2.6),
}


def plot_relocated_flattening(target_pool="BBU_15"):
    assign_df = pd.read_csv(MG_DIR / "rrh_assignments_relocated_k35_mg_comparison.csv", dtype={"rrh_id": str})
    metrics_df = pd.read_csv(MG_DIR / "bbu_pool_mg_metrics_relocated_k35.csv")
    rrh_profs = pd.read_csv(RRH_PROFILES_FILE, dtype={"rrh_id": str})

    traffic_cols = [c for c in rrh_profs.columns if c.startswith("traffic_") and c.endswith("_mb")]
    hours = np.arange(len(traffic_cols)) / 6.0

    merged = assign_df.merge(rrh_profs[["rrh_id", *traffic_cols]], on="rrh_id", how="inner")
    pool_profs = (
        merged.groupby(["scenario", "assigned_bbu_pool"])[traffic_cols]
        .sum()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), constrained_layout=True)
    fig.patch.set_facecolor("#fbfbf8")

    # Panel A: Curva normalizada (T_pool(t) / T_peak)
    ax = axes[0]
    sub_pool = pool_profs[pool_profs["assigned_bbu_pool"] == target_pool]
    for scen, (label, color, ls, lw) in RELOC_STYLES.items():
        row = sub_pool[sub_pool["scenario"] == scen].iloc[0]
        curve = row[traffic_cols].to_numpy(dtype=float) / 1000.0
        par = curve.max() / curve.mean()
        ax.plot(hours, curve / curve.max(), color=color, linestyle=ls, linewidth=lw, label=f"{label} (PAR={par:.2f})")

    ax.set_title(f"A. Normalized Load Curve — {target_pool} (K=35)", loc="left", fontweight="bold")
    ax.set_xlabel("Hour of weekday")
    ax.set_ylabel("Normalized load ($T_{pool}(t) / T^{peak}_{pool}$)")
    ax.set_xticks(range(0, 25, 4))
    ax.set_ylim(0.1, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True, facecolor="white", loc="lower right")

    # Panel B: Peak shaving en Relocated (MG-optimized)
    ax = axes[1]
    opt_scen = "Relocated (MG-optimized), multiplexing gain balanced"
    curve_opt = sub_pool[sub_pool["scenario"] == opt_scen].iloc[0][traffic_cols].to_numpy(dtype=float) / 1000.0
    m_row = metrics_df[(metrics_df["assigned_bbu_pool"] == target_pool) & (metrics_df["scenario"] == opt_scen)].iloc[0]

    sum_peaks = float(m_row["sum_rrh_peaks_gb_per_10min"])
    pool_peak = float(m_row["pool_peak_gb_per_10min"])
    mg_val = float(m_row["multiplexing_gain"])

    ax.plot(hours, curve_opt, color="#7d3c98", linewidth=2.5, label="Aggregated pool load $T_{pool}(t)$")
    ax.fill_between(hours, curve_opt, color="#7d3c98", alpha=0.14)
    ax.axhline(sum_peaks, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Sum of RRH peaks ({sum_peaks:.1f} GB/10m)")
    ax.axhline(pool_peak, color="#2c3e50", linestyle=":", linewidth=1.6, label=f"Aggregated peak ({pool_peak:.1f} GB/10m)")
    ax.annotate("", xy=(15.0, pool_peak), xytext=(15.0, sum_peaks), arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.6))
    ax.text(15.4, (pool_peak + sum_peaks) / 2.0, f"MG = {mg_val:.2f}\n(-{(1.0 - 1.0 / mg_val) * 100:.1f}%)", color="#c0392b", fontweight="bold", va="center", fontsize=9)

    ax.set_title(f"B. Peak Shaving — {target_pool} (Relocated MG-Opt)", loc="left", fontweight="bold")
    ax.set_xlabel("Hour of weekday")
    ax.set_ylabel("Traffic load (GB / 10 min)")
    ax.set_xticks(range(0, 25, 4))
    ax.set_ylim(0, sum_peaks * 1.12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True, facecolor="white", loc="lower right")

    # Panel C: PAR ordenado en los 35 pools
    ax = axes[2]
    for scen, (label, color, ls, lw) in RELOC_STYLES.items():
        arr = pool_profs[pool_profs["scenario"] == scen][traffic_cols].to_numpy(dtype=float)
        pars = np.sort(arr.max(axis=1) / arr.mean(axis=1))
        ax.plot(np.arange(1, len(pars) + 1), pars, color=color, linestyle=ls, linewidth=lw, label=f"{label} (μ={pars.mean():.3f})")

    ax.set_title("C. Sorted Peak-to-Average Ratio Across Pools", loc="left", fontweight="bold")
    ax.set_xlabel("Pools sorted from flattest to peakiest (1..35)")
    ax.set_ylabel("Peak-to-Average Ratio ($T^{peak}_{pool} / \\overline{T}_{pool}$)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True, facecolor="white", loc="upper left")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Gráfica guardada en: {OUTPUT_FILE}")


if __name__ == "__main__":
    plot_relocated_flattening(target_pool="BBU_15")