import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pyproj import Transformer

if __package__:
    from .generate_traffic_map import (
        BOUNDARY_FILE,
        OUTPUT_DIR,
        SCENARIO_FILE,
        TRAFFIC_CATEGORIES,
        classify_scenario,
        validate_classification,
    )
else:
    from generate_traffic_map import (
        BOUNDARY_FILE,
        OUTPUT_DIR,
        SCENARIO_FILE,
        TRAFFIC_CATEGORIES,
        classify_scenario,
        validate_classification,
    )


CATEGORY_STYLES = {
    "Residential": {"color": "#2878b5", "marker": "o"},
    "Office": {"color": "#e38b24", "marker": "s"},
    "Mixed": {"color": "#2a9d68", "marker": "^"},
}
METRIC_CRS = "EPSG:25831"
DEFAULT_OUTPUT = OUTPUT_DIR / "scenario_traffic_classification_map.png"


def read_boundary_rings(path):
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


def create_static_map(
    classification,
    boundary_file,
    output_file,
    title="Traffic classification of scenario cells",
    subtitle=None,
):
    validate_classification(classification)
    if classification[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Classification contains invalid coordinates.")

    transformer = Transformer.from_crs(
        "EPSG:4326",
        METRIC_CRS,
        always_xy=True,
    )
    figure, axis = plt.subplots(figsize=(11, 9), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    for ring in read_boundary_rings(boundary_file):
        longitudes = [longitude for longitude, _ in ring]
        latitudes = [latitude for _, latitude in ring]
        eastings, northings = transformer.transform(longitudes, latitudes)
        axis.plot(
            [value / 1000 for value in eastings],
            [value / 1000 for value in northings],
            color="#707780",
            linewidth=1.1,
            zorder=1,
        )

    category_counts = (
        classification["traffic_category"]
        .value_counts()
        .reindex(TRAFFIC_CATEGORIES, fill_value=0)
    )
    for category in TRAFFIC_CATEGORIES:
        subset = classification[
            classification["traffic_category"] == category
        ]
        if subset.empty:
            continue
        eastings, northings = transformer.transform(
            subset["longitude"].tolist(),
            subset["latitude"].tolist(),
        )
        style = CATEGORY_STYLES[category]
        axis.scatter(
            [value / 1000 for value in eastings],
            [value / 1000 for value in northings],
            marker=style["marker"],
            s=28,
            color=style["color"],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.9,
            label=f"{category} ({category_counts[category]:,})",
            zorder=3,
        )

    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.06)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.5)
    axis.set_xlabel("Easting (km)")
    axis.set_ylabel("Northing (km)")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            linestyle="none",
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markersize=7,
            label=f"{category} ({category_counts[category]:,})",
        )
        for category, style in CATEGORY_STYLES.items()
        if category_counts[category] > 0
    ]
    axis.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    figure.suptitle(
        title,
        x=0.08,
        ha="left",
        fontsize=19,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.93,
        subtitle or f"{len(classification):,} cells classified",
        color="#4b5563",
        fontsize=11,
    )

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return category_counts


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Classify scenario cells with the existing AMB/OSM method and "
            "create a static PNG map."
        )
    )
    parser.add_argument("--scenario", type=Path, default=SCENARIO_FILE)
    parser.add_argument("--boundary", type=Path, default=BOUNDARY_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    classification = classify_scenario(scenario_file=args.scenario)
    category_counts = create_static_map(
        classification,
        boundary_file=args.boundary,
        output_file=args.output,
    )
    print(f"Static traffic-classification map saved: {args.output.resolve()}")
    print(f"Total cells classified: {len(classification):,}")
    print(category_counts.to_string())


if __name__ == "__main__":
    main()
