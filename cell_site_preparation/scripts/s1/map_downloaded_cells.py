import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pyproj import Transformer


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SELECTION = (
    PROJECT_ROOT / "_shared" / "data" / "processed" / "scenario_sites.csv"
)
DEFAULT_BOUNDARY = (
    PROJECT_ROOT / "_shared" / "data" / "input" / "working_area_900km2.kml"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "cell_site_preparation"
    / "outputs"
    / "selected_cell_sites_map.png"
)


def parse_coordinates(row, record_number, path):
    try:
        latitude = float(row["latitude"])
        longitude = float(row["longitude"])
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid coordinates in record {record_number} of {path}."
        ) from None
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise ValueError(
            f"Coordinates out of range in record {record_number} of {path}."
        )
    return latitude, longitude


def read_selected_coordinates(path):
    selected = {"real": [], "synthetic": []}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"latitude", "longitude", "is_synthetic"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path} must contain latitude, longitude, and "
                "is_synthetic columns."
            )

        for record_number, row in enumerate(reader, start=1):
            synthetic_value = row["is_synthetic"].strip().lower()
            if synthetic_value not in {"true", "false"}:
                raise ValueError(
                    f"Invalid is_synthetic value in record {record_number} "
                    f"of {path}."
                )
            site_type = "synthetic" if synthetic_value == "true" else "real"
            selected[site_type].append(
                parse_coordinates(row, record_number, path)
            )

    if not any(selected.values()):
        raise ValueError(f"No selected site records found in {path}.")
    return selected


def read_boundary_polygons(path):
    root = ET.parse(path).getroot()
    polygons = []
    for polygon in root.findall(".//{*}Polygon"):
        rings = []
        for boundary in polygon.findall(
            "./{*}outerBoundaryIs/{*}LinearRing/{*}coordinates"
        ) + polygon.findall(
            "./{*}innerBoundaryIs/{*}LinearRing/{*}coordinates"
        ):
            if not boundary.text:
                continue
            ring = []
            for token in boundary.text.split():
                values = token.split(",")
                if len(values) < 2:
                    raise ValueError(f"Invalid coordinate in boundary file {path}.")
                ring.append((float(values[0]), float(values[1])))
            if len(ring) < 3:
                raise ValueError(f"Invalid polygon ring in boundary file {path}.")
            rings.append(ring)
        if rings:
            polygons.append(rings)

    if not polygons:
        raise ValueError(f"No polygon boundaries found in {path}.")
    return polygons


def create_map(selected_path, boundary_path, output_path):
    selected = read_selected_coordinates(selected_path)
    polygons = read_boundary_polygons(boundary_path)
    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:25831",
        always_xy=True,
    )

    figure, axis = plt.subplots(figsize=(11, 9), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    for polygon in polygons:
        for ring in polygon:
            ring_longitudes = [longitude for longitude, _ in ring]
            ring_latitudes = [latitude for _, latitude in ring]
            ring_eastings, ring_northings = transformer.transform(
                ring_longitudes,
                ring_latitudes,
            )
            axis.plot(
                [value / 1000 for value in ring_eastings],
                [value / 1000 for value in ring_northings],
                color="#d18b24",
                linewidth=1.6,
                zorder=3,
            )

    for site_type, marker in (("real", "o"), ("synthetic", "^")):
        coordinates = selected[site_type]
        if not coordinates:
            continue
        selected_latitudes = [latitude for latitude, _ in coordinates]
        selected_longitudes = [longitude for _, longitude in coordinates]
        selected_eastings, selected_northings = transformer.transform(
            selected_longitudes,
            selected_latitudes,
        )
        axis.scatter(
            [value / 1000 for value in selected_eastings],
            [value / 1000 for value in selected_northings],
            s=17,
            marker=marker,
            color="#1769aa" if site_type == "real" else "#d62728",
            edgecolors="white",
            linewidths=0.25,
            alpha=0.95,
            rasterized=True,
            zorder=4,
        )
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.06)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.5)
    axis.set_xlabel("Easting (km)")
    axis.set_ylabel("Northing (km)")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    legend_handles = []
    for site_type, marker in (("real", "o"), ("synthetic", "^")):
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="none",
                markerfacecolor=(
                    "#1769aa" if site_type == "real" else "#d62728"
                ),
                markeredgecolor="white",
                markersize=7,
                label=f"Selected {site_type} sites "
                f"({len(selected[site_type]):,})",
            )
        )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="#d18b24",
            linewidth=1.6,
            label="Study area boundary",
        )
    )
    axis.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    figure.suptitle(
        "Selected cellular sites",
        x=0.08,
        ha="left",
        fontsize=19,
        fontweight="bold",
    )
    summary = (
        f"{len(selected['real']):,} real + "
        f"{len(selected['synthetic']):,} synthetic selected"
    )
    figure.text(
        0.08,
        0.93,
        summary,
        color="#4b5563",
        fontsize=11,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return sum(len(coordinates) for coordinates in selected.values())


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create a static map showing only selected real and synthetic "
            "sites."
        )
    )
    parser.add_argument("--selected", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    site_count = create_map(
        args.selected,
        args.boundary,
        args.output,
    )
    print(f"Static selected-site map saved: {args.output.resolve()}")
    print(f"Selected site records mapped: {site_count:,}")


if __name__ == "__main__":
    main()
