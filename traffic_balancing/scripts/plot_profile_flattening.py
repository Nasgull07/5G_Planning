#!/usr/bin/env python3
"""Visualiza el aplanamiento de curvas de tráfico tras aplicar Maximise MG."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULT_DIR = Path("traffic_balancing/results/multiplexing_gain")
OUTPUT_FILE = Path("traffic_balancing/outputs/multiplexing_gain/pool_profile_flattening_k35.png")

STRATEGIES = {
    "Area split, nearest-pool assignment": ("Nearest-pool", "#2878b5", "--", 1.6),
    "Area split, RRH-count balanced": ("RRH-count balanced", "#e38b24", "--", 1.6),
    "Area split, traffic balanced": ("Traffic balanced", "#2a9d68", "--", 1.6),
    "Area split, multiplexing gain balanced": ("MG balanced", "#8e44ad", "-", 2.6),
}


def plot_flattening(pool_count=35, target_pool="BBU_27"):
    profs = pd.read_csv(RESULT_DIR / "bbu_traffic_by_pool_10min_mg_comparison.csv")
    metrics = pd.read_csv(RESULT_DIR / "bbu_pool_mg_metrics_fixed.csv")

    traffic_cols = [c for c in profs.columns if c.startswith("traffic_")]
    hours = np.arange(len(traffic_cols)) / 6.0  # 144 intervalos de 10 min -> 0..24 h

    k_profs = profs[profs["pool_count"] == pool_count].copy()
    k_metrics = metrics[metrics["pool_count"] == pool_count].copy()

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    fig.patch.set_facecolor("#fbfbf8")

    # Panel A: Curva normalizada (T_pool(t) / T_peak) para visualizar el aplanamiento
    ax = axes[0]
    sub_pool = k_profs[k_profs["assigned_bbu_pool"] == target_pool]
    for scen, (label, color, ls, lw) in STRATEGIES.items():
        row = sub_pool[sub_pool["scenario"] == scen].iloc[0]
        curve = row[traffic_cols].to_numpy(dtype=float) / 1000.0
        par = curve.max() / curve.mean()
        ax.plot(
            hours,
            curve / curve.max(),
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{label} (PAR={par:.2f})",
        )
    ax.set_title(f"A. Normalized Load Curve — {target_pool} (K={pool_count})", loc="left", fontweight="bold")
    ax.set_xlabel("Hour of weekday")
    ax.set_ylabel("Normalized load ($T_{pool}(t) / T^{peak}_{pool}$)")
    ax.set_xticks(range(0, 25, 4))
    ax.set_ylim(0.1, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", loc="lower right")

    # Panel B: Curva agregada real vs. suma de picos individuales (peak shaving)
    ax = axes[1]
    mg_scen = "Area split, multiplexing gain balanced"
    curve_mg = sub_pool[sub_pool["scenario"] == mg_scen].iloc[0][traffic_cols].to_numpy(dtype=float) / 1000.0
    m_row = k_metrics[
        (k_metrics["assigned_bbu_pool"] == target_pool) & (k_metrics["scenario"] == mg_scen)
    ].iloc[0]

    sum_peaks = float(m_row["sum_rrh_peaks_gb_per_10min"])
    pool_peak = float(m_row["pool_peak_gb_per_10min"])
    mg_val = float(m_row["multiplexing_gain"])

    ax.plot(hours, curve_mg, color="#8e44ad", linewidth=2.5, label="Aggregated pool load $T_{pool}(t)$")
    ax.fill_between(hours, curve_mg, color="#8e44ad", alpha=0.14)
    ax.axhline(sum_peaks, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Sum of RRH peaks ({sum_peaks:.1f} GB/10m)")
    ax.axhline(pool_peak, color="#2c3e50", linestyle=":", linewidth=1.6, label=f"Aggregated peak ({pool_peak:.1f} GB/10m)")
    ax.annotate(
        "",
        xy=(15.0, pool_peak),
        xytext=(15.0, sum_peaks),
        arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.6),
    )
    ax.text(
        15.4,
        (pool_peak + sum_peaks) / 2.0,
        f"MG = {mg_val:.2f}\n(-{(1.0 - 1.0 / mg_val) * 100:.1f}%)",
        color="#c0392b",
        fontweight="bold",
        va="center",
        fontsize=9,
    )
    ax.set_title(f"B. Peak Shaving Effect — {target_pool} (MG Balanced)", loc="left", fontweight="bold")
    ax.set_xlabel("Hour of weekday")
    ax.set_ylabel("Traffic load (GB / 10 min)")
    ax.set_xticks(range(0, 25, 4))
    ax.set_ylim(0, sum_peaks * 1.12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True, facecolor="white", loc="lower right")

    # Panel C: Relación Pico-Promedio (PAR) ordenada en todos los pools
    ax = axes[2]
    for scen, (label, color, ls, lw) in STRATEGIES.items():
        arr = k_profs[k_profs["scenario"] == scen][traffic_cols].to_numpy(dtype=float)
        pars = np.sort(arr.max(axis=1) / arr.mean(axis=1))
        ax.plot(
            np.arange(1, len(pars) + 1),
            pars,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{label} (μ={pars.mean():.3f})",
        )
    ax.set_title("C. Sorted Peak-to-Average Ratio Across Pools", loc="left", fontweight="bold")
    ax.set_xlabel(f"Pools sorted from flattest to peakiest (1..{pool_count})")
    ax.set_ylabel("Peak-to-Average Ratio ($T^{peak}_{pool} / \\overline{T}_{pool}$)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Gráfica guardada en: {OUTPUT_FILE}")


if __name__ == "__main__":
    plot_flattening(pool_count=35, target_pool="BBU_27")