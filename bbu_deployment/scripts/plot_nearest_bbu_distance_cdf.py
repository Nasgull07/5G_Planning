import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .bbu_average_distance import (
        DEFAULT_INPUT,
        POOL_COUNTS,
        allocate_nearest_pools,
        load_scenario_rrhs,
    )
else:
    from bbu_average_distance import (
        DEFAULT_INPUT,
        POOL_COUNTS,
        allocate_nearest_pools,
        load_scenario_rrhs,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "bbu_deployment"
    / "outputs"
    / "bbu_nearest_distance_cdf_k25-45.png"
)
DEFAULT_CSV = (
    PROJECT_ROOT
    / "bbu_deployment"
    / "results"
    / "bbu_nearest_distance_cdf_data.csv"
)
CURVE_COLORS = ("#2878b5", "#e38b24", "#2a9d68", "#d34e8c", "#7056a8")


def calculate_nearest_distances(
    rrh_ids,
    coordinates,
    pool_counts=POOL_COUNTS,
):
    coordinates = np.asarray(coordinates, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) == 0
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("RRH coordinates must be a non-empty finite N-by-2 array.")
    if len(rrh_ids) != len(coordinates):
        raise ValueError("RRH IDs and coordinates must have the same length.")

    distances_by_pool_count = {}
    for pool_count in pool_counts:
        _, _, distances = allocate_nearest_pools(coordinates, pool_count)
        distances_by_pool_count[pool_count] = distances / 1000.0
    return distances_by_pool_count


def create_cdf_plot(distances_by_pool_count, output_path):
    if not distances_by_pool_count:
        raise ValueError("At least one pool-count distance series is required.")

    figure, axis = plt.subplots(figsize=(11, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    for index, (pool_count, distances) in enumerate(
        sorted(distances_by_pool_count.items())
    ):
        distances = np.asarray(distances, dtype=float)
        if (
            distances.ndim != 1
            or len(distances) == 0
            or not np.isfinite(distances).all()
            or np.any(distances < 0)
        ):
            raise ValueError(
                f"Distances for K={pool_count} must be a non-empty "
                "finite non-negative series."
            )
        sorted_distances = np.sort(distances)
        cumulative = np.arange(1, len(sorted_distances) + 1) / len(sorted_distances)
        mean_distance = float(sorted_distances.mean())
        axis.step(
            sorted_distances,
            cumulative,
            where="post",
            color=CURVE_COLORS[index % len(CURVE_COLORS)],
            linewidth=2,
            label=f"{pool_count} pools (mean {mean_distance:.2f} km)",
        )

    axis.set_xlabel("Distance to nearest BBU pool (km)")
    axis.set_ylabel("Cumulative proportion of RRHs")
    axis.set_ylim(0, 1.02)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.6)
    axis.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
    axis.set_title("Nearest-BBU distance CDF", loc="left", fontweight="bold")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def save_distance_table(rrh_ids, distances_by_pool_count, output_csv):
    table = pd.DataFrame({"rrh_id": list(rrh_ids)})
    for pool_count, distances in sorted(distances_by_pool_count.items()):
        table[f"nearest_distance_k{pool_count}_km"] = distances
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)
    return output_csv


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot nearest-BBU distance CDFs for 25, 30, 35, 40, and 45 pools "
            "using the average-distance-only placement algorithm."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    rrhs = load_scenario_rrhs(args.scenario)
    from pyproj import Transformer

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
    rrh_ids = rrhs["rrh_id"].astype(str).tolist()
    distances_by_pool_count = calculate_nearest_distances(
        rrh_ids,
        coordinates,
    )
    create_cdf_plot(distances_by_pool_count, args.output)
    save_distance_table(rrh_ids, distances_by_pool_count, args.output_csv)

    print(f"Nearest-BBU distance CDF saved: {args.output.resolve()}")
    print(f"Per-RRH distances saved: {args.output_csv.resolve()}")
    for pool_count, distances in sorted(distances_by_pool_count.items()):
        print(
            f"K={pool_count}: mean={distances.mean():.3f} km, "
            f"median={np.median(distances):.3f} km, "
            f"max={distances.max():.3f} km"
        )


if __name__ == "__main__":
    main()
