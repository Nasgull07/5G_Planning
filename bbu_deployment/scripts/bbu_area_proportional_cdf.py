#!/usr/bin/env python3
"""Generate area-proportional BBU placements and nearest-distance CDFs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pyproj import Transformer

if __package__:
    from .bbu_initial_assignment_kmedian import (
        classify_rrhs_by_territories,
        compute_proportional_quotas,
        k_medoids_kmedian_zoned,
        load_rrhs,
        load_territories_from_kml,
    )
else:
    from bbu_initial_assignment_kmedian import (
        classify_rrhs_by_territories,
        compute_proportional_quotas,
        k_medoids_kmedian_zoned,
        load_rrhs,
        load_territories_from_kml,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "_shared" / "data" / "processed" / "scenario_sites.csv"
DEFAULT_BOUNDARY = PROJECT_ROOT / "_shared" / "data" / "input" / "separated_area.kml"
DEFAULT_OUTPUTS = PROJECT_ROOT / "bbu_deployment" / "outputs" / "area_proportional"
DEFAULT_RESULTS = PROJECT_ROOT / "bbu_deployment" / "results" / "area_proportional"
POOL_COUNTS = (25, 30, 35, 40, 45)
CDF_COLORS = ("#2878b5", "#e38b24", "#2a9d68", "#d34e8c", "#7056a8")


def nearest_pool_assignments(
    rrhs,
    coordinates,
    pool_indices,
    zone_ids,
    pool_zone_ids,
    territories,
):
    pool_indices = np.asarray(pool_indices, dtype=int)
    pool_zone_ids = np.asarray(pool_zone_ids, dtype=int)
    distances = np.linalg.norm(
        coordinates[:, np.newaxis, :] - coordinates[pool_indices][np.newaxis, :, :],
        axis=2,
    )
    nearest_indices = np.argmin(distances, axis=1)
    nearest_pool_zones = pool_zone_ids[nearest_indices]
    assigned = pd.DataFrame({
        "rrh_id": rrhs["rrh_id"].astype(str).to_numpy(),
        "rrh_area_id": zone_ids + 1,
        "rrh_area": [territories[index]["name"] for index in zone_ids],
        "nearest_bbu_pool": [
            f"BBU_{index + 1:02d}" for index in nearest_indices
        ],
        "bbu_area_id": nearest_pool_zones + 1,
        "bbu_area": [
            territories[index]["name"] for index in nearest_pool_zones
        ],
        "distance_to_nearest_bbu_km": (
            distances[np.arange(len(coordinates)), nearest_indices] / 1000
        ),
        "cross_area_link": zone_ids != nearest_pool_zones,
    })
    return assigned, distances


def create_area_cdf(
    distance_data,
    area_counts,
    area_shares,
    territories,
    output_path,
):
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6),
        sharey=True,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#fbfbf8")
    panels = (
        ("Area 1", 1),
        ("Area 2", 2),
        ("All RRHs", 0),
    )

    for axis, (panel_name, area_id) in zip(axes, panels):
        if area_id:
            title = (
                f"{panel_name}: {territories[area_id - 1]['name']}\n"
                f"{area_counts[area_id - 1]:,} RRHs "
                f"({area_shares[area_id - 1]:.1f}%)"
            )
        else:
            title = f"{panel_name}: {sum(area_counts):,} RRHs"

        for index, pool_count in enumerate(POOL_COUNTS):
            selected = distance_data["pool_count"] == pool_count
            if area_id:
                selected &= distance_data["rrh_area_id"] == area_id
            values = np.sort(
                distance_data.loc[
                    selected,
                    "distance_to_nearest_bbu_km",
                ].to_numpy(dtype=float)
            )
            cumulative = np.arange(1, len(values) + 1) / len(values)
            axis.step(
                values,
                cumulative,
                where="post",
                color=CDF_COLORS[index % len(CDF_COLORS)],
                linewidth=1.8,
                label=f"K={pool_count}",
            )

        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Distance to nearest BBU pool (km)")
        axis.set_ylim(0, 1.02)
        axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
        axis.set_axisbelow(True)
        axis.legend(frameon=True, facecolor="white", fontsize=8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    axes[0].set_ylabel("Cumulative proportion of RRHs")
    figure.suptitle(
        "Nearest-BBU distance CDF with BBU quotas proportional to area RRH counts",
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


def run_analysis(
    scenario_path=DEFAULT_INPUT,
    boundary_path=DEFAULT_BOUNDARY,
    output_dir=DEFAULT_OUTPUTS,
    result_dir=DEFAULT_RESULTS,
):
    rrhs = load_rrhs(str(scenario_path))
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
    area_shares = area_counts / len(rrhs) * 100
    output_root = Path(output_dir)
    result_root = Path(result_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    nearest_distance_rows = []
    all_pair_distance_tables = []
    for pool_count in POOL_COUNTS:
        quotas = compute_proportional_quotas(zone_ids, pool_count)
        medoids = np.asarray(
            k_medoids_kmedian_zoned(
                X=coordinates,
                zone_ids=zone_ids,
                zone_quotas=quotas,
                max_dist_per_rrh_m=np.full(len(rrhs), np.inf),
                assignment_mode="nearest",
                balance_weight=0.0,
            ),
            dtype=int,
        )
        pool_zone_ids = zone_ids[medoids]
        actual_quotas = np.bincount(pool_zone_ids, minlength=2)
        if not np.array_equal(actual_quotas, quotas):
            raise RuntimeError(
                f"K={pool_count} produced area quotas {actual_quotas.tolist()}, "
                f"expected {quotas}."
            )

        assignments, distances = nearest_pool_assignments(
            rrhs,
            coordinates,
            medoids,
            zone_ids,
            pool_zone_ids,
            territories,
        )
        assignments.insert(0, "pool_count", pool_count)
        nearest_distance_rows.append(assignments)

        pool_ids = [f"BBU_{index + 1:02d}" for index in range(pool_count)]
        pool_locations = rrhs.iloc[medoids].reset_index(drop=True).copy()
        pool_locations.insert(0, "bbu_pool", pool_ids)
        pool_locations.insert(1, "bbu_area_id", pool_zone_ids + 1)
        pool_locations.insert(
            2,
            "bbu_area",
            [territories[index]["name"] for index in pool_zone_ids],
        )
        pool_locations["easting_m"] = coordinates[medoids, 0]
        pool_locations["northing_m"] = coordinates[medoids, 1]
        assigned_counts = np.bincount(
            assignments["nearest_bbu_pool"].str.replace("BBU_", "", regex=False).astype(int) - 1,
            minlength=pool_count,
        )
        pool_locations["assigned_rrh_count"] = assigned_counts
        pool_path = result_root / f"bbu_pool_locations_area_proportional_k{pool_count}.csv"
        pool_locations.to_csv(pool_path, index=False, encoding="utf-8-sig")

        rrh_indices = np.repeat(np.arange(len(rrhs)), pool_count)
        pool_indices = np.tile(np.arange(pool_count), len(rrhs))
        pair_table = pd.DataFrame({
            "pool_count": pool_count,
            "rrh_id": rrhs["rrh_id"].astype(str).to_numpy()[rrh_indices],
            "rrh_area_id": zone_ids[rrh_indices] + 1,
            "rrh_area": [
                territories[index]["name"] for index in zone_ids[rrh_indices]
            ],
            "bbu_pool": np.asarray(pool_ids)[pool_indices],
            "bbu_area_id": pool_zone_ids[pool_indices] + 1,
            "bbu_area": [
                territories[index]["name"] for index in pool_zone_ids[pool_indices]
            ],
            "distance_km": distances[rrh_indices, pool_indices] / 1000,
        })
        pair_table["is_nearest_bbu"] = (
            pair_table["distance_km"].to_numpy()
            == assignments["distance_to_nearest_bbu_km"].to_numpy()[rrh_indices]
        )
        all_pair_distance_tables.append(pair_table)

        cross_count = int(assignments["cross_area_link"].sum())
        distance_values = assignments["distance_to_nearest_bbu_km"]
        row = {
            "pool_count": pool_count,
            "area1_name": territories[0]["name"],
            "area1_rrh_count": int(area_counts[0]),
            "area1_rrh_share_pct": float(area_shares[0]),
            "area1_bbu_quota": int(quotas[0]),
            "area1_bbu_share_pct": float(quotas[0] / pool_count * 100),
            "area2_name": territories[1]["name"],
            "area2_rrh_count": int(area_counts[1]),
            "area2_rrh_share_pct": float(area_shares[1]),
            "area2_bbu_quota": int(quotas[1]),
            "area2_bbu_share_pct": float(quotas[1] / pool_count * 100),
            "rrhs_snapped_to_nearest_area_boundary": int(snapped_count),
            "mean_nearest_distance_km": float(distance_values.mean()),
            "median_nearest_distance_km": float(distance_values.median()),
            "p95_nearest_distance_km": float(distance_values.quantile(0.95)),
            "max_nearest_distance_km": float(distance_values.max()),
            "cross_area_nearest_links": cross_count,
            "cross_area_nearest_link_share_pct": float(cross_count / len(rrhs) * 100),
            "pool_locations_csv": str(pool_path),
        }
        summary_rows.append(row)
        print(
            f"K={pool_count}: quotas={quotas} "
            f"(RRH shares={area_shares[0]:.1f}%/{area_shares[1]:.1f}%), "
            f"mean/p95/max nearest distance="
            f"{distance_values.mean():.3f}/{distance_values.quantile(0.95):.3f}/"
            f"{distance_values.max():.3f} km, cross-area nearest links={cross_count}"
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = result_root / "area_proportional_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    distance_data = pd.concat(nearest_distance_rows, ignore_index=True)
    distance_data_path = result_root / "rrh_nearest_bbu_distances_area_proportional.csv"
    distance_data.to_csv(distance_data_path, index=False, encoding="utf-8-sig")
    pair_distance_path = result_root / "rrh_bbu_pair_distances_area_proportional.csv"
    pd.concat(all_pair_distance_tables, ignore_index=True).to_csv(
        pair_distance_path,
        index=False,
        encoding="utf-8-sig",
    )
    cdf_path = create_area_cdf(
        distance_data,
        area_counts,
        area_shares,
        territories,
        output_root / "nearest_bbu_distance_cdf_area_proportional.png",
    )
    print(f"CDF figure: {cdf_path.resolve()}")
    print(f"Area allocation summary: {summary_path.resolve()}")
    print(f"All-pool distance table: {pair_distance_path.resolve()}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare nearest-BBU distance CDFs when BBU counts are split "
            "proportionally between two areas."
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
