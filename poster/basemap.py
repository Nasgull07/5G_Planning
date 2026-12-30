"""Draw the poster's base map from the project's OpenStreetMap extract. Only needed once: writes basemap.json."""

import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import shapely
from shapely.ops import polygonize

os.environ.setdefault("OSM_MAX_TMPFILE_SIZE", "1500")  # MB kept in memory while reading the extract
HERE = Path(__file__).resolve().parent
OSM = HERE.parent / "_shared/data/input/osm/cataluna-latest.osm.pbf"
DENSITY = HERE.parent / "planificador_5g/data/residential_density.geojson"
LONLAT = (1.68, 41.20, 2.32, 41.68)
METRIC = "EPSG:25831"
# Map window in metres (EPSG:25831): the study area with a small margin.
WEST, SOUTH, EAST, NORTH = 394_800, 4_567_000, 438_400, 4_608_400
SEA_POINT = shapely.Point(434_000, 4_572_000)


def read(layer, columns, where):
    table = pyogrio.read_dataframe(OSM, layer=layer, bbox=LONLAT, columns=columns, where=where)
    return table.to_crs(METRIC)


def path(geometry):
    """SVG path in km from the top-left corner of the window."""
    parts = []
    for piece in shapely.get_parts(geometry):
        rings = [piece.exterior, *piece.interiors] if piece.geom_type == "Polygon" else [piece]
        for ring in rings:
            xy = np.round((shapely.get_coordinates(ring) - (WEST, NORTH)) * (1e-3, -1e-3), 2)
            parts.append("M" + "L".join(f"{x:g} {y:g}" for x, y in xy))
    return "".join(parts)


def main():
    window = shapely.box(WEST, SOUTH, EAST, NORTH)
    lines = read(
        "lines", ["highway", "waterway", "other_tags"],
        "highway IN ('motorway','trunk') OR waterway = 'river' OR other_tags LIKE '%\"natural\"=>\"coastline\"%'",
    )
    areas = read("multipolygons", ["landuse", "natural"],
                 "landuse IN ('residential','industrial','commercial','retail','forest') OR natural = 'wood'")
    areas["geometry"] = areas.geometry.make_valid().simplify(20)
    areas = areas[areas.intersects(window)]

    coast = lines[lines["other_tags"].fillna("").str.contains('"coastline"')].geometry.union_all()
    frame = shapely.box(*gpd.GeoSeries([shapely.box(*LONLAT)], crs=4326).to_crs(METRIC).total_bounds).buffer(-2500)
    pieces = list(polygonize(shapely.union_all([frame.exterior, coast.intersection(frame)])))
    sea = next(piece for piece in pieces if piece.contains(SEA_POINT))

    def merged(mask, grow, smallest):
        """One simplified shape: neighbouring blocks are joined and specks dropped."""
        shape = areas[mask].geometry.buffer(grow, resolution=2).union_all().buffer(-grow, quad_segs=2).intersection(window)
        shape = shapely.union_all([p for p in shapely.get_parts(shape) if p.area > smallest])
        return shape.simplify(35)

    is_wood = (areas["landuse"] == "forest") | (areas["natural"] == "wood")
    # OpenStreetMap leaves central Barcelona untagged; the AMB density fills it in.
    dense = gpd.read_file(DENSITY).to_crs(METRIC).query("densresi21 > 60").geometry.union_all().simplify(35)
    layers = {
        "sea": sea.intersection(window).simplify(25),
        "wood": merged(is_wood, 60, 400_000),
        "city": merged(~is_wood, 60, 60_000).union(dense),
        "river": lines[lines["waterway"] == "river"].geometry.union_all().intersection(window).simplify(40),
        "road": shapely.line_merge(
            lines[lines["highway"] == "motorway"].geometry.union_all().intersection(window)).simplify(40),
    }
    out = {"west": WEST, "north": NORTH, "width_km": (EAST - WEST) / 1000, "height_km": (NORTH - SOUTH) / 1000}
    out["paths"] = {name: path(shape) for name, shape in layers.items()}
    (HERE / "basemap.json").write_text(json.dumps(out), encoding="utf-8")
    print({name: f"{len(p) // 1024} KB" for name, p in out["paths"].items()})


if __name__ == "__main__":
    main()
