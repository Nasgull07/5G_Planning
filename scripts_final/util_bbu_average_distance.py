import argparse
import colorsys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from pyproj import Transformer
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT / "_shared" / "data" / "processed" / "scenario_sites.csv"
)
DEFAULT_BOUNDARY = (
    PROJECT_ROOT / "_shared" / "data" / "input" / "working_area_900km2.kml"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "scripts_final" / "outputs" / "bbu_average_distance"
POOL_COUNTS = (25, 30, 35, 40, 45)


def load_scenario_rrhs(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Scenario sites CSV not found: {path}")

    rrhs = pd.read_csv(path)
    required = {"latitude", "longitude"}
    if not required.issubset(rrhs.columns):
        raise ValueError(
            f"{path} must contain latitude and longitude columns."
        )

    try:
        rrhs["latitude"] = pd.to_numeric(rrhs["latitude"], errors="raise")
        rrhs["longitude"] = pd.to_numeric(rrhs["longitude"], errors="raise")
    except (TypeError, ValueError):
        raise ValueError(f"{path} contains invalid coordinates.") from None

    coordinates = rrhs[["latitude", "longitude"]].to_numpy(dtype=float)
    if (
        not np.isfinite(coordinates).all()
        or np.any((coordinates[:, 0] < -90) | (coordinates[:, 0] > 90))
        or np.any((coordinates[:, 1] < -180) | (coordinates[:, 1] > 180))
    ):
        raise ValueError(f"{path} contains coordinates outside valid ranges.")
    if rrhs.empty:
        raise ValueError(f"No RRH records found in {path}.")
    return rrhs


def pairwise_distances(coordinates: np.ndarray) -> np.ndarray:
    differences = coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :]
    return np.sqrt(np.sum(differences * differences, axis=2))


def select_k_medoids(
    distances: np.ndarray,
    pool_count: int,
    max_iterations: int = 100,
    max_distance_m: float | None = None,
) -> np.ndarray:
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("The pairwise distance matrix must be square.")
    point_count = distances.shape[0]
    if not 1 <= pool_count <= point_count:
        raise ValueError(
            f"Pool count must be between 1 and {point_count}; received {pool_count}."
        )

    if max_distance_m is not None:
        if not np.isfinite(max_distance_m) or max_distance_m <= 0:
            raise ValueError("Maximum distance must be a positive finite value.")
        coverage = distances <= max_distance_m
        if not coverage.any(axis=1).all():
            uncovered_count = int(np.sum(~coverage.any(axis=1)))
            raise ValueError(
                f"No feasible placement can cover {uncovered_count} RRHs "
                f"within {max_distance_m / 1000:g} km, even with a pool "
                "at every RRH."
            )
        coverage_constraints = vstack(
            (
                csr_matrix(coverage.astype(float)),
                csr_matrix(np.ones((1, point_count))),
            ),
            format="csr",
        )
        lower_bounds = np.concatenate(
            (np.ones(point_count), np.array([0.0]))
        )
        upper_bounds = np.concatenate(
            (np.full(point_count, np.inf), np.array([float(pool_count)]))
        )
        cover_solution = milp(
            c=np.ones(point_count),
            integrality=np.ones(point_count),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(
                coverage_constraints,
                lower_bounds,
                upper_bounds,
            ),
            options={"time_limit": 120},
        )
        if cover_solution.x is None:
            raise ValueError(
                f"Could not find a feasible placement for K={pool_count} "
                f"within {max_distance_m / 1000:g} km: "
                f"{cover_solution.message}"
            )
        medoids = np.flatnonzero(cover_solution.x > 0.5).tolist()
        if len(medoids) > pool_count or not coverage[:, medoids].any(axis=1).all():
            raise ValueError(
                f"Could not establish a feasible placement for K={pool_count} "
                f"within {max_distance_m / 1000:g} km: "
                f"{cover_solution.message}"
            )
        nearest_distances = np.min(distances[:, medoids], axis=1)

        while len(medoids) < pool_count:
            reductions = np.maximum(
                nearest_distances[:, np.newaxis] - distances,
                0.0,
            ).sum(axis=0)
            reductions[medoids] = -np.inf
            next_medoid = int(np.argmax(reductions))
            medoids.append(next_medoid)
            nearest_distances = np.minimum(
                nearest_distances,
                distances[:, next_medoid],
            )

        if np.any(nearest_distances > max_distance_m):
            uncovered_count = int(np.sum(nearest_distances > max_distance_m))
            raise ValueError(
                f"No feasible placement found for K={pool_count} "
                f"within {max_distance_m / 1000:g} km; "
                f"{uncovered_count} RRHs remain uncovered."
            )
    else:
        medoids = [int(np.argmin(distances.sum(axis=0)))]
        nearest_distances = distances[:, medoids[0]].copy()

        while len(medoids) < pool_count:
            reductions = np.maximum(
                nearest_distances[:, np.newaxis] - distances,
                0.0,
            ).sum(axis=0)
            reductions[medoids] = -np.inf
            next_medoid = int(np.argmax(reductions))
            medoids.append(next_medoid)
            nearest_distances = np.minimum(
                nearest_distances,
                distances[:, next_medoid],
            )

    for _ in range(max_iterations):
        best_cost = float(np.min(distances[:, medoids], axis=1).sum())
        best_swap = None
        best_swap_cost = best_cost

        for medoid_slot in range(pool_count):
            other_medoids = medoids[:medoid_slot] + medoids[medoid_slot + 1 :]
            if other_medoids:
                base_distances = np.min(distances[:, other_medoids], axis=1)
            else:
                base_distances = np.full(point_count, np.inf)

            candidate_costs = np.minimum(
                base_distances[:, np.newaxis],
                distances,
            ).sum(axis=0)
            if max_distance_m is not None:
                uncovered = base_distances > max_distance_m
                if uncovered.any():
                    feasible_candidates = np.all(
                        distances[uncovered] <= max_distance_m,
                        axis=0,
                    )
                    candidate_costs[~feasible_candidates] = np.inf
            candidate_costs[medoids] = np.inf
            candidate = int(np.argmin(candidate_costs))
            if candidate_costs[candidate] < best_swap_cost - 1e-6:
                best_swap_cost = float(candidate_costs[candidate])
                best_swap = medoid_slot, candidate

        if best_swap is None:
            break
        medoids[best_swap[0]] = best_swap[1]

    return np.asarray(medoids, dtype=int)


def allocate_nearest_pools(
    coordinates: np.ndarray,
    pool_count: int,
    max_distance_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coordinates = np.asarray(coordinates, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or len(coordinates) == 0
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("RRH coordinates must be a non-empty finite N-by-2 array.")
    distances = pairwise_distances(coordinates)
    medoids = select_k_medoids(
        distances,
        pool_count,
        max_distance_m=max_distance_m,
    )
    medoids = np.asarray(
        sorted(
            medoids.tolist(),
            key=lambda index: (coordinates[index, 0], coordinates[index, 1]),
        ),
        dtype=int,
    )
    assigned_pools = np.argmin(distances[:, medoids], axis=1)
    assigned_distances = distances[
        np.arange(len(coordinates)),
        medoids[assigned_pools],
    ]
    if (
        max_distance_m is not None
        and np.any(assigned_distances > max_distance_m + 1e-6)
    ):
        raise RuntimeError("The selected BBU locations do not cover every RRH.")
    return medoids, assigned_pools, assigned_distances


def pool_colors(pool_count: int) -> list[tuple[float, float, float]]:
    golden_ratio = 0.618033988749895
    return [
        colorsys.hsv_to_rgb((index * golden_ratio) % 1.0, 0.72, 0.82)
        for index in range(pool_count)
    ]


def pool_marker_sizes(
    assigned_pools: np.ndarray,
    pool_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    loads = np.bincount(assigned_pools, minlength=pool_count)
    return loads, 80 + 20 * np.power(loads, 1.5)


def read_boundary_rings(path: Path) -> list[list[tuple[float, float]]]:
    root = ET.parse(path).getroot()
    rings = []
    for polygon in root.findall(".//{*}Polygon"):
        coordinate_elements = (
            polygon.findall(
                "./{*}outerBoundaryIs/{*}LinearRing/{*}coordinates"
            )
            + polygon.findall(
                "./{*}innerBoundaryIs/{*}LinearRing/{*}coordinates"
            )
        )
        for element in coordinate_elements:
            if not element.text:
                continue
            ring = []
            for token in element.text.split():
                values = token.split(",")
                if len(values) < 2:
                    raise ValueError(f"Invalid coordinate in boundary file {path}.")
                ring.append((float(values[0]), float(values[1])))
            if len(ring) < 3:
                raise ValueError(f"Invalid polygon ring in boundary file {path}.")
            rings.append(ring)

    if not rings:
        raise ValueError(f"No polygon boundaries found in {path}.")
    return rings


def create_map(
    rrhs: pd.DataFrame,
    coordinates: np.ndarray,
    medoids: np.ndarray,
    assigned_pools: np.ndarray,
    boundary_path: Path,
    output_path: Path,
    max_distance_km: float | None = None,
) -> float:
    pool_count = len(medoids)
    colors = pool_colors(pool_count)
    rrh_colors = [colors[index] for index in assigned_pools]
    pool_loads, pool_sizes = pool_marker_sizes(assigned_pools, pool_count)

    figure, axis = plt.subplots(figsize=(13, 10), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:25831",
        always_xy=True,
    )
    for ring in read_boundary_rings(boundary_path):
        longitudes = [longitude for longitude, _ in ring]
        latitudes = [latitude for _, latitude in ring]
        eastings, northings = transformer.transform(longitudes, latitudes)
        axis.plot(
            np.asarray(eastings) / 1000,
            np.asarray(northings) / 1000,
            color="#707780",
            linewidth=1.0,
            zorder=0,
        )

    medoid_coordinates = coordinates[medoids]
    segments = np.stack(
        (coordinates, medoid_coordinates[assigned_pools]),
        axis=1,
    ) / 1000
    axis.add_collection(
        LineCollection(
            segments,
            colors=rrh_colors,
            linewidths=0.35,
            linestyles="dotted",
            alpha=0.18,
            zorder=1,
        )
    )
    axis.scatter(
        coordinates[:, 0] / 1000,
        coordinates[:, 1] / 1000,
        color="#aeb7c2",
        s=5,
        alpha=0.55,
        edgecolors="none",
        rasterized=True,
        zorder=3,
    )
    axis.scatter(
        medoid_coordinates[:, 0] / 1000,
        medoid_coordinates[:, 1] / 1000,
        marker="*",
        s=pool_sizes,
        color="black",
        edgecolors="white",
        linewidths=0.55,
        zorder=5,
    )

    for pool_index, (easting, northing) in enumerate(medoid_coordinates, start=1):
        axis.annotate(
            f"{pool_index:02d}",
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
                "alpha": 0.8,
            },
            zorder=6,
        )

    assigned_distances_km = np.linalg.norm(
        coordinates - medoid_coordinates[assigned_pools],
        axis=1,
    ) / 1000
    mean_distance_km = float(assigned_distances_km.mean())
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.06)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.5)
    axis.set_xlabel("Easting (km)")
    axis.set_ylabel("Northing (km)")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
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
            alpha=0.55,
            label="RRH-to-BBU links (background)",
        ),
    ]
    legend_handles.extend(
        Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markerfacecolor="black",
            markeredgecolor="#f8fafc",
            markeredgewidth=0.7,
            markersize=min(
                16.0,
                3.0 + 0.18 * float(np.sqrt(80 + 20 * load**1.5)),
            ),
            label=f"BBU load: {load} RRHs",
        )
        for load in load_legend_values
    )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="#707780",
            linewidth=1.0,
            label="Study area outline",
        )
    )
    axis.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8,
    )
    figure.suptitle(
        f"Average-distance BBU allocation - {pool_count} pools"
        + (
            f" (≤ {max_distance_km:g} km)"
            if max_distance_km is not None
            else " (no distance limit)"
        ),
        x=0.08,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.93,
        f"{len(rrhs):,} RRHs | Mean nearest-BBU distance: "
        f"{mean_distance_km:.2f} km | Maximum: "
        f"{assigned_distances_km.max():.2f} km",
        color="#4b5563",
        fontsize=10,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return mean_distance_km


def generate_maps(
    input_path: Path = DEFAULT_INPUT,
    boundary_path: Path = DEFAULT_BOUNDARY,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_distance_km: float | None = None,
) -> list[Path]:
    if max_distance_km is not None and (
        not np.isfinite(max_distance_km) or max_distance_km <= 0
    ):
        raise ValueError("Maximum distance must be a positive finite value.")
    rrhs = load_scenario_rrhs(input_path)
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
    output_paths = []

    for pool_count in POOL_COUNTS:
        medoids, assigned_pools, _ = allocate_nearest_pools(
            coordinates,
            pool_count,
            max_distance_m=(
                max_distance_km * 1000
                if max_distance_km is not None
                else None
            ),
        )
        distance_suffix = (
            f"_max{max_distance_km:g}km"
            if max_distance_km is not None
            else ""
        )
        output_path = output_dir / (
            f"bbu_average_distance_k{pool_count}{distance_suffix}.png"
        )
        mean_distance_km = create_map(
            rrhs,
            coordinates,
            medoids,
            assigned_pools,
            boundary_path,
            output_path,
            max_distance_km,
        )
        print(
            f"K={pool_count}: mean nearest-BBU distance "
            f"{mean_distance_km:.2f} km; map saved to {output_path.resolve()}"
        )
        output_paths.append(output_path)

    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Allocate RRHs to nearest BBU medoids using average distance only "
            "and create maps for 25, 30, 35, 40, and 45 pools."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-distance-km",
        type=float,
        help=(
            "Optional hard limit for every RRH-to-nearest-BBU distance. "
            "BBU placement minimizes total nearest distance while respecting it."
        ),
    )
    args = parser.parse_args()
    try:
        generate_maps(
            args.input,
            args.boundary,
            args.output_dir,
            args.max_distance_km,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
