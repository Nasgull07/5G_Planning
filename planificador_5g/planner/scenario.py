"""Steps 1 and 2: pick the RRHs, then give each one a traffic category and a capacity."""

import json
import math
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

DATA = Path(__file__).resolve().parents[1] / "data"
METRIC_CRS = "EPSG:25831"
EARTH_M = 6_371_000.0
CATEGORIES = ("Residential", "Office", "Mixed")
OFFICE_RADIUS_M = 500
# Index 0 is the smaller polygon of zones.kml, index 1 the larger one.
ZONE_NAMES = ("Barcelona", "Rest of the area")

_to_metric = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)


# ---------------------------------------------------------------- geometry

@lru_cache
def load_polygons(filename):
    """Polygons of a KML file, in lon/lat, from the smallest to the largest."""
    polygons = []
    for node in ET.parse(DATA / filename).getroot().findall(".//{*}Polygon"):
        rings = {
            kind: [
                [tuple(map(float, token.split(",")[:2])) for token in item.text.split()]
                for item in node.findall(f"./{{*}}{kind}BoundaryIs/{{*}}LinearRing/{{*}}coordinates")
            ]
            for kind in ("outer", "inner")
        }
        polygons.append(shapely.Polygon(rings["outer"][0], rings["inner"]))
    if not polygons:
        raise ValueError(f"{filename} contains no polygons.")
    return sorted(polygons, key=lambda polygon: polygon.area)


def project(sites):
    """RRH coordinates in metres, as an (N, 2) array."""
    return np.column_stack(
        _to_metric.transform(sites["longitude"].to_numpy(), sites["latitude"].to_numpy())
    )


def classify_zones(xy):
    """Zone index of each point; points just outside both zones take the nearest one."""
    zones = [
        shapely.transform(polygon, lambda c: np.column_stack(_to_metric.transform(c[:, 0], c[:, 1])))
        for polygon in load_polygons("zones.kml")
    ]
    if len(zones) != 2:
        raise ValueError(f"zones.kml must have 2 polygons but has {len(zones)}.")
    points = shapely.points(xy)
    return np.argmin([shapely.distance(zone, points) for zone in zones], axis=0)


def _haversine_m(lat_a, lon_a, lat_b, lon_b):
    p1, p2 = math.radians(lat_a), math.radians(lat_b)
    h = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon_b - lon_a) / 2) ** 2
    )
    return 2 * EARTH_M * math.asin(math.sqrt(min(1.0, h)))


# ---------------------------------------------------------------- step 1: RRHs

@lru_cache
def load_cells():
    """The Infoantenas dataset, one row per station."""
    return pd.read_csv(DATA / "cellular_sites.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def _real_locations(rng):
    """Unique 4G/5G locations; stations sharing coordinates become one RRH."""
    locations = defaultdict(lambda: {"ids": set(), "technologies": set(), "operators": defaultdict(set)})
    for row in load_cells().to_dict("records"):
        technology = row["clasificacion_asumida"].strip()
        if technology not in {"4G", "5G"}:
            continue
        location = locations[(round(float(row["latitude"]), 8), round(float(row["longitude"]), 8))]
        location["technologies"].add(technology)
        site_id = (row["Gis_ID"] or row["Gis_Codigo"]).strip()
        if site_id:
            location["ids"].add(site_id)
        for operator in filter(None, map(str.strip, row["operador"].split(";"))):
            location["operators"][operator].add(technology)

    rows = []
    for (lat, lon), location in locations.items():
        technology = max(location["technologies"])  # "5G" > "4G"
        operators = sorted(o for o, used in location["operators"].items() if technology in used)
        rows.append({
            "rrh_id": json.dumps(sorted(location["ids"]), ensure_ascii=False),
            "latitude": lat,
            "longitude": lon,
            "operator": rng.choice(operators) if operators else "",
            "technology": technology,
            "is_synthetic": False,
        })
    return rows


def _synthetic_locations(count, real_rows, min_distance_m, seed, max_attempts=10_000):
    area = shapely.unary_union(load_polygons("study_area.kml"))
    shapely.prepare(area)
    min_lon, min_lat, max_lon, max_lat = area.bounds
    lon_scale = EARTH_M * math.cos(math.radians((min_lat + max_lat) / 2))

    def cell_of(lat, lon):
        return (
            math.floor(math.radians(lon) * lon_scale / min_distance_m),
            math.floor(math.radians(lat) * EARTH_M / min_distance_m),
        )

    occupied = defaultdict(list)
    for row in real_rows:
        occupied[cell_of(row["latitude"], row["longitude"])].append((row["latitude"], row["longitude"]))

    rng = random.Random(seed)
    rows = []
    for number in range(1, count + 1):
        for _ in range(max_attempts):
            lat, lon = rng.uniform(min_lat, max_lat), rng.uniform(min_lon, max_lon)
            if not shapely.contains_xy(area, lon, lat):
                continue
            gx, gy = cell_of(lat, lon)
            neighbours = (
                other
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for other in occupied.get((gx + dx, gy + dy), ())
            )
            if all(_haversine_m(lat, lon, *other) >= min_distance_m for other in neighbours):
                break
        else:
            raise ValueError(
                f"Only {len(rows)} of {count} synthetic RRHs fit. "
                "Reduce the number or the minimum spacing."
            )
        occupied[(gx, gy)].append((lat, lon))
        rows.append({
            "rrh_id": f"SYN_RRH_{number:05d}",
            "latitude": round(lat, 8),
            "longitude": round(lon, 8),
            "operator": "SYNTHETIC",
            "technology": "4G",  # synthetic RRHs are assumed to have LTE capacity
            "is_synthetic": True,
        })
    return rows


def build_scenario(real=400, synthetic=100, min_distance_m=200.0, seed=42):
    """Random real RRHs plus synthetic ones kept at least min_distance_m apart."""
    if real < 1 or synthetic < 0 or min_distance_m <= 0:
        raise ValueError("At least 1 real RRH and a spacing greater than 0 are needed.")
    rng = random.Random(seed)
    eligible = _real_locations(rng)
    if real > len(eligible):
        raise ValueError(f"Only {len(eligible)} real 4G/5G locations are available, but {real} were requested.")
    rows = rng.sample(eligible, real)
    sites = pd.DataFrame(rows + _synthetic_locations(synthetic, rows, min_distance_m, seed))
    sites["zone"] = classify_zones(project(sites))
    return sites


# ---------------------------------------------------------------- step 2: category and capacity

def lte_capacity_mbps(resource_blocks=100, efficiency=5.5547, layers=4):
    """Theoretical LTE downlink peak, 20 MHz and 4x4 MIMO, after control overhead."""
    x = 2 ** layers
    overhead = (
        4 * layers * 20 * resource_blocks + (24 - x) * 10 * resource_blocks + 6 * (24 + 24 + 48 - x)
    ) / (12 * resource_blocks * 7 * 20)
    return resource_blocks * 12 * 14 * 1e3 * efficiency * (1 - overhead) * 1e-6 * layers


def nr_capacity_mbps(resource_blocks=273, numerology=1, layers=4):
    """Theoretical NR downlink peak, 100 MHz TDD, 256QAM and 4x4 MIMO (TS 38.306)."""
    symbol_s = 1e-3 / (14 * 2 ** numerology)
    return 8 * 0.75 * (948 / 1024) * (resource_blocks * 12 / symbol_s) * (1 - 0.14) * 1e-6 * layers


def _categories_from_data(sites, office_threshold):
    """Census-area residential density plus offices within 500 m of each RRH."""
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*project(sites).T), crs=METRIC_CRS)
    areas = gpd.read_file(DATA / "residential_density.geojson").to_crs(METRIC_CRS)
    matches = gpd.sjoin(points, areas, how="left", predicate="within")
    density = matches.loc[~matches.index.duplicated(), "densresi21"].to_numpy(dtype=float)
    # RRHs without density data compare as False, so they fall back to Residential below.
    low = np.nanquantile(density, 1 / 3) if np.isfinite(density).any() else np.nan

    offices = pd.read_csv(DATA / "offices.csv")
    tree = shapely.STRtree(shapely.points(offices[["x_25831", "y_25831"]].to_numpy()))
    rrh_index, _ = tree.query(points.geometry.to_numpy(), predicate="dwithin", distance=OFFICE_RADIUS_M)
    office = np.bincount(rrh_index, minlength=len(sites)) >= office_threshold

    return np.select(
        [(density > low) & office, (density <= low) & office], ["Mixed", "Office"], "Residential"
    )


def _random_categories(count, percentages, seed):
    """Exact shares (largest remainder), shuffled over the RRHs."""
    if any(value < 0 for value in percentages) or not math.isclose(sum(percentages), 100, abs_tol=1e-6):
        raise ValueError("Traffic percentages must not be negative and must add up to 100.")
    exact = [count * value / 100 for value in percentages]
    counts = [math.floor(value) for value in exact]
    by_remainder = sorted(range(3), key=lambda i: exact[i] - counts[i], reverse=True)
    for index in by_remainder[: count - sum(counts)]:
        counts[index] += 1
    categories = [name for name, amount in zip(CATEGORIES, counts) for _ in range(amount)]
    random.Random(seed).shuffle(categories)
    return categories


def add_traffic(sites, mode="data", office_threshold=5, percentages=(50, 20, 30), seed=42):
    """Add traffic_category and capacity_mbps to every RRH."""
    if mode not in {"data", "random"}:
        raise ValueError(f"Unknown traffic mode: {mode!r}")
    sites = sites.copy()
    sites["traffic_category"] = (
        _categories_from_data(sites, office_threshold)
        if mode == "data"
        else _random_categories(len(sites), percentages, seed)
    )
    capacity = {"4G": lte_capacity_mbps(), "5G": nr_capacity_mbps()}
    sites["capacity_mbps"] = sites["technology"].map(capacity)
    return sites


# ---------------------------------------------------------------- demand

TIMES = [f"{minute // 60:02d}:{minute % 60:02d}" for minute in range(0, 1440, 10)]


@lru_cache
def _weekday_profiles():
    """Mean Monday-Friday normalised profile of each category: {name: 144 values in 0..1}."""
    table = pd.read_csv(DATA / "traffic_profiles.csv")
    if len(table) != len(TIMES):
        raise ValueError(f"traffic_profiles.csv must have {len(TIMES)} rows.")
    return {
        name: table[[f"thp_{day}_xu17_{name.lower()}" for day in ("mon", "tue", "wed", "thu", "fri")]]
        .mean(axis=1)
        .to_numpy()
        for name in CATEGORIES
    }


def demand_gb(sites):
    """Mean weekday traffic of each RRH in GB per 10 minutes, shape (N, 144)."""
    profiles = _weekday_profiles()
    shape = np.array([profiles[name] for name in sites["traffic_category"]])
    gb_at_full_rate = sites["capacity_mbps"].to_numpy()[:, None] * 600 / 8 / 1000
    return shape * gb_at_full_rate
