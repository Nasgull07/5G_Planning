#!/usr/bin/env python3
"""Multiplexing Gain BBU-RRH balancing (fixed and MG-relocated pool layouts).

Implements the Maximise Multiplexing Gain algorithm (Monteiro, 2016,
Section 3.2.4 Eqs. 3.20-3.21 and Section 3.3.6 / Figure 3.8) over the 144
10-minute weekday traffic slots, with optional per-pool capacity constraints
(--max-pool-capacity) across all time slots.

Keeps only the two MG-optimization strategies starting from the RRH-count
balanced BBU pool coordinates (cmp_02_area_rrh_count_balance_comparison.py):
  - 2a: Area split, multiplexing gain balanced (fixed positions, --k-pools)
  - 2b: Relocated (MG-optimized), multiplexing gain balanced
        (parameterized K via --relocated-k-pools, default: 35)
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pyproj import Transformer

if __package__:
    from .cmp_04_realistic_weekday_traffic_analysis import (
        POOL_COUNTS,
        SAMPLES_PER_DAY,
        SAMPLES_PER_HOUR,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
        build_global_10min_profile,
        build_mean_weekday_traffic,
        build_realistic_profile_data,
        find_global_peak,
    )
    from .util_generate_rrh_traffic_load import DAYS, generate_traffic_load
else:
    from cmp_04_realistic_weekday_traffic_analysis import (
        POOL_COUNTS,
        SAMPLES_PER_DAY,
        SAMPLES_PER_HOUR,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
        build_global_10min_profile,
        build_mean_weekday_traffic,
        build_realistic_profile_data,
        find_global_peak,
    )
    from util_generate_rrh_traffic_load import DAYS, generate_traffic_load


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_FILE = (
    BASE_DIR / "_shared" / "data" / "processed" / "scenario_sites.csv"
)
DEFAULT_SCHEDULE_FILE = (
    BASE_DIR / "_shared" / "data" / "input" / "traffic_schedule.csv"
)
DEFAULT_BOUNDARY_FILE = (
    BASE_DIR / "_shared" / "data" / "input" / "separated_area.kml"
)
DEFAULT_PROFILE_FILE = (
    BASE_DIR
    / "scripts_final"
    / "results"
    / "realistic_weekday_traffic"
    / "realistic_weekday_traffic_per_rrh_by_10min.csv"
)
DEFAULT_FIXED_ASSIGNMENTS_DIR = (
    BASE_DIR / "scripts_final" / "results" / "area_load_balance_comparison"
)
DEFAULT_RESULT_DIR = BASE_DIR / "scripts_final" / "results" / "multiplexing_gain"
DEFAULT_OUTPUT_DIR = BASE_DIR / "scripts_final" / "outputs" / "multiplexing_gain"

RELOCATED_POOL_COUNT = 35
MG_BALANCED = "Area split, multiplexing gain balanced"
RELOCATED_FOR_MG = "Relocated (MG-optimized), multiplexing gain balanced"

CAPACITY_UNITS = ("gb_per_10min", "gbph")
SERVED_STATUS = "served"
UNSERVED_DISTANCE = "unserved_distance"
UNSERVED_CAPACITY = "unserved_capacity"

STRATEGY_COLORS = {
    MG_BALANCED: "#2000f0",
    RELOCATED_FOR_MG: "#f47e00",
}
AREA_COLORS = ("#2878b5", "#c44536")
BOUNDARY_NAME_MAP = {
    "Zona 1 - Resto del Área (Vallès, Baix Llobregat y El Prat)": "A2 - Peripheral",
    "Zona 2 - Barcelona (Badalona, Barcelona y Cornellà)": "A1 - Urban",
}


def _pool_sort_key(pool_id):
    """Sort BBU pool IDs numerically by suffix (matching cmp_03), with string fallback."""
    text = str(pool_id)
    tail = text.rsplit("_", 1)[-1]
    if tail.isdigit():
        return (0, int(tail), text)
    return (1, 0, text)


def _unique_ordered_ints(values):
    """Preserve user order while removing duplicate K values and validating > 0."""
    seen = set()
    ordered = []
    for raw in values:
        val = int(raw)
        if val <= 0:
            raise ValueError(f"Pool count K must be positive; received {val}.")
        if val not in seen:
            seen.add(val)
            ordered.append(val)
    return tuple(ordered)


def capacity_to_mb_per_10min(capacity, unit="gb_per_10min"):
    """Convert an optional pool capacity ceiling into MB per 10-minute slot."""
    if capacity is None:
        return None
    if isinstance(capacity, bool):
        raise ValueError("Maximum pool capacity must be a positive number.")
    value = float(capacity)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Maximum pool capacity must be finite and positive.")
    if unit == "gb_per_10min":
        return value * 1000.0
    if unit == "gbph":
        return value * 1000.0 / SAMPLES_PER_HOUR
    raise ValueError(f"Unsupported capacity unit {unit!r}; choose from {CAPACITY_UNITS}.")


def compute_pool_multiplexing_gain(sum_rrh_peaks, pool_profile):
    """Return G_mux,p = sum(T_peak_RRH,i) / T_peak_pool,p (Monteiro Eq. 3.20)."""
    pool_peak = float(np.max(pool_profile))
    if pool_peak <= 0.0:
        return 0.0
    return float(sum_rrh_peaks / pool_peak)


def compute_network_multiplexing_gain(sum_served_rrh_peaks, pool_profiles):
    """Return global G_mux = sum(T_peak_RRH,i) / sum(T_peak_pool,p) (Eq. 3.21)."""
    if pool_profiles.size == 0:
        return math.nan
    total_pool_peaks = float(np.max(pool_profiles, axis=1).sum())
    if total_pool_peaks <= 0.0:
        return math.nan
    return float(sum_served_rrh_peaks / total_pool_peaks)


def _project_lon_lat(longitudes, latitudes):
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:25831", always_xy=True)
    eastings, northings = transformer.transform(
        np.asarray(longitudes, dtype=float),
        np.asarray(latitudes, dtype=float),
    )
    return np.column_stack((eastings, northings))


def _read_kml_boundary_groups(boundary_path):
    """Read polygon rings grouped by KML Placemark (outer and inner rings)."""
    path = Path(boundary_path) if boundary_path is not None else None
    if path is None or not path.is_file():
        return []

    root = ET.parse(path).getroot()
    groups = []

    def _extract_polygon_rings(polygon_elem):
        outer_rings = []
        hole_rings = []
        for elem in polygon_elem.findall(
            "./{*}outerBoundaryIs/{*}LinearRing/{*}coordinates"
        ):
            if elem.text:
                pts = [
                    (float(tok.split(",")[0]), float(tok.split(",")[1]))
                    for tok in elem.text.split()
                    if len(tok.split(",")) >= 2
                ]
                if len(pts) >= 3:
                    outer_rings.append(np.asarray(pts, dtype=float))
        for elem in polygon_elem.findall(
            "./{*}innerBoundaryIs/{*}LinearRing/{*}coordinates"
        ):
            if elem.text:
                pts = [
                    (float(tok.split(",")[0]), float(tok.split(",")[1]))
                    for tok in elem.text.split()
                    if len(tok.split(",")) >= 2
                ]
                if len(pts) >= 3:
                    hole_rings.append(np.asarray(pts, dtype=float))
        return outer_rings, hole_rings

    placemarks = root.findall(".//{*}Placemark")
    for idx, placemark in enumerate(placemarks):
        polygons = placemark.findall(".//{*}Polygon")
        if not polygons:
            continue
        name_elem = placemark.find("./{*}name")
        name = (
            name_elem.text.strip()
            if name_elem is not None and name_elem.text
            else f"Area {idx + 1}"
        )
        name = BOUNDARY_NAME_MAP.get(name, name)
        outer_all, hole_all = [], []
        for poly in polygons:
            outer_r, hole_r = _extract_polygon_rings(poly)
            outer_all.extend(outer_r)
            hole_all.extend(hole_r)
        if outer_all:
            groups.append({"name": name, "outer": outer_all, "holes": hole_all})

    if not groups:
        outer_all, hole_all = [], []
        for poly in root.findall(".//{*}Polygon"):
            outer_r, hole_r = _extract_polygon_rings(poly)
            outer_all.extend(outer_r)
            hole_all.extend(hole_r)
        if outer_all:
            groups.append({"name": "Study area", "outer": outer_all, "holes": hole_all})

    return groups


def load_or_build_weekday_profiles(
    scenario_sites,
    scenario_file=DEFAULT_SCENARIO_FILE,
    profile_file=DEFAULT_PROFILE_FILE,
    schedule_file=DEFAULT_SCHEDULE_FILE,
    raw_load_file=None,
):
    """Load and validate precomputed 10-minute weekday mean profiles (cmp_04), or generate them."""
    expected_rrhs = set(scenario_sites["rrh_id"].astype(str))
    profile_path = Path(profile_file) if profile_file is not None else None
    cap_cols = {"traffic_category", "capacity_technology", "phy_capacity_max_mbph"}

    if profile_path is not None and profile_path.is_file():
        profiles = pd.read_csv(profile_path, dtype={"rrh_id": str})
        required = {"rrh_id", "traffic_category", *TRAFFIC_COLUMNS}
        if required.issubset(profiles.columns) and set(profiles["rrh_id"]) == expected_rrhs:
            if cap_cols.issubset(scenario_sites.columns) and cap_cols.issubset(profiles.columns):
                # Strict check from cmp_04 to reject stale cached profiles.
                return build_realistic_profile_data(scenario_sites, profiles)
            ordered = (
                scenario_sites[["rrh_id"]]
                .astype({"rrh_id": str})
                .merge(profiles, on="rrh_id", how="inner", validate="one_to_one")
            )
            values = ordered[list(TRAFFIC_COLUMNS)].apply(pd.to_numeric, errors="raise")
            arr = values.to_numpy(dtype=float)
            if np.isfinite(arr).all() and (arr >= 0).all():
                ordered.loc[:, list(TRAFFIC_COLUMNS)] = values
                return ordered

    if raw_load_file is None:
        raw_load_file = DEFAULT_RESULT_DIR / "rrh_traffic_load_current_scenario.csv"
    raw_load_file = Path(raw_load_file)
    raw_load_file.parent.mkdir(parents=True, exist_ok=True)
    generated = generate_traffic_load(
        scenario_file=scenario_file,
        schedule_file=schedule_file,
        output_file=raw_load_file,
        assume_first_sample_at_midnight=True,
    )
    if generated != len(expected_rrhs) * len(DAYS) * SAMPLES_PER_DAY:
        raise ValueError("Generated traffic sample count does not match the scenario.")
    loads = pd.read_csv(
        raw_load_file,
        dtype={"rrh_id": str, "day_of_week": str, "time": str},
    )
    metadata = scenario_sites.copy()
    if "site_id" not in metadata.columns:
        metadata["site_id"] = metadata["rrh_id"]
    weekday_profiles = build_mean_weekday_traffic(loads, metadata)
    if cap_cols.issubset(scenario_sites.columns):
        return build_realistic_profile_data(scenario_sites, weekday_profiles)
    return weekday_profiles


def build_area_feasible_table(
    scenario_sites,
    area_metadata,
    pool_locations,
):
    """Compute exact RRH-to-pool distance matrix and area-feasible candidates."""
    site_cols = ["rrh_id", "latitude", "longitude"]
    if "site_id" in scenario_sites.columns:
        site_cols.append("site_id")
    sites = scenario_sites[site_cols].copy()
    sites["rrh_id"] = sites["rrh_id"].astype(str)
    if sites["rrh_id"].duplicated().any():
        raise ValueError("Duplicate RRH IDs in scenario sites.")

    meta = area_metadata[["rrh_id", "rrh_area_id", "rrh_area", "distance_limit_km"]].copy()
    meta["rrh_id"] = meta["rrh_id"].astype(str)
    merged = sites.merge(
        meta,
        on="rrh_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(sites):
        raise ValueError("Area metadata does not cover all scenario RRHs.")

    pools = pool_locations.copy()
    pools["bbu_pool"] = pools["bbu_pool"].astype(str)
    if pools["bbu_pool"].duplicated().any():
        raise ValueError("Duplicate BBU pool IDs in pool locations.")
    pools = (
        pools.assign(_sort_key=pools["bbu_pool"].map(_pool_sort_key))
        .sort_values("_sort_key")
        .drop(columns="_sort_key")
        .reset_index(drop=True)
    )

    rrh_xy = _project_lon_lat(merged["longitude"], merged["latitude"])
    pool_xy = pools[["easting_m", "northing_m"]].to_numpy(dtype=float)
    distance_matrix_km = (
        np.hypot(
            rrh_xy[:, np.newaxis, 0] - pool_xy[np.newaxis, :, 0],
            rrh_xy[:, np.newaxis, 1] - pool_xy[np.newaxis, :, 1],
        )
        / 1000.0
    )
    limits_km = merged["distance_limit_km"].to_numpy(dtype=float)
    feasible_mask = distance_matrix_km <= limits_km[:, np.newaxis] + 1e-9
    return merged, pools, distance_matrix_km, feasible_mask


def balance_by_multiplexing_gain(
    rrh_ids,
    pool_ids,
    distance_matrix_km,
    feasible_mask,
    rrh_profiles_mb,
    max_pool_capacity_mb=None,
):
    """Assign RRHs to BBU pools following Monteiro's Maximise MG algorithm (Fig. 3.8)."""
    rrh_ids = [str(x) for x in rrh_ids]
    pool_ids = [str(x) for x in pool_ids]
    n_rrhs = len(rrh_ids)
    n_pools = len(pool_ids)
    if distance_matrix_km.shape != (n_rrhs, n_pools) or feasible_mask.shape != (n_rrhs, n_pools):
        raise ValueError("Distance/feasibility matrix shape does not match RRHs and pools.")
    if rrh_profiles_mb.shape[0] != n_rrhs or rrh_profiles_mb.ndim != 2:
        raise ValueError("RRH profile matrix must have shape (n_rrhs, n_slots).")
    if not np.isfinite(rrh_profiles_mb).all() or (rrh_profiles_mb < 0).any():
        raise ValueError("RRH traffic profiles must be finite and non-negative.")
    if max_pool_capacity_mb is not None:
        if not math.isfinite(max_pool_capacity_mb) or max_pool_capacity_mb <= 0:
            raise ValueError("max_pool_capacity_mb must be finite and positive.")

    n_slots = rrh_profiles_mb.shape[1]
    rrh_peaks = rrh_profiles_mb.max(axis=1)
    cap_tol = 1e-9

    pool_profiles = np.zeros((n_pools, n_slots), dtype=float)
    pool_sum_peaks = np.zeros(n_pools, dtype=float)
    pool_counts = np.zeros(n_pools, dtype=int)
    pool_mg = np.zeros(n_pools, dtype=float)

    assigned_pool_idx = np.full(n_rrhs, -1, dtype=int)
    status = [SERVED_STATUS] * n_rrhs
    stage = [""] * n_rrhs
    order = np.zeros(n_rrhs, dtype=int)
    step = 0

    def _fits_capacity(pool_idx, rrh_idx):
        if max_pool_capacity_mb is None:
            return True
        return bool(
            np.max(pool_profiles[pool_idx] + rrh_profiles_mb[rrh_idx])
            <= max_pool_capacity_mb + cap_tol
        )

    def _commit(rrh_idx, pool_idx, stage_label):
        nonlocal step
        step += 1
        assigned_pool_idx[rrh_idx] = pool_idx
        pool_profiles[pool_idx] += rrh_profiles_mb[rrh_idx]
        pool_sum_peaks[pool_idx] += rrh_peaks[rrh_idx]
        pool_counts[pool_idx] += 1
        pool_mg[pool_idx] = compute_pool_multiplexing_gain(
            pool_sum_peaks[pool_idx], pool_profiles[pool_idx]
        )
        status[rrh_idx] = SERVED_STATUS
        stage[rrh_idx] = stage_label
        order[rrh_idx] = step

    # Phase 1: check feasibility and assign single-option RRHs first (Fig. 3.8).
    pool_candidates = [set() for _ in range(n_pools)]
    remaining = set()
    for rrh_idx in sorted(range(n_rrhs), key=lambda i: rrh_ids[i]):
        dist_feasible = np.flatnonzero(feasible_mask[rrh_idx])
        if len(dist_feasible) == 0:
            status[rrh_idx] = UNSERVED_DISTANCE
            stage[rrh_idx] = UNSERVED_DISTANCE
            continue

        if max_pool_capacity_mb is not None and rrh_peaks[rrh_idx] > max_pool_capacity_mb + cap_tol:
            status[rrh_idx] = UNSERVED_CAPACITY
            stage[rrh_idx] = UNSERVED_CAPACITY
            continue

        if len(dist_feasible) == 1:
            p_idx = int(dist_feasible[0])
            if _fits_capacity(p_idx, rrh_idx):
                _commit(rrh_idx, p_idx, "fixed")
            else:
                status[rrh_idx] = UNSERVED_CAPACITY
                stage[rrh_idx] = UNSERVED_CAPACITY
        else:
            remaining.add(rrh_idx)
            for p_idx in dist_feasible:
                pool_candidates[int(p_idx)].add(rrh_idx)

    # Phase 2 & 3: sort pools by MG and iteratively add the RRH that maximises MG.
    available = [True] * n_pools
    while any(available):
        active_pools = [p for p in range(n_pools) if available[p]]
        if not active_pools:
            break

        for p in active_pools:
            pool_candidates[p] &= remaining
            if not pool_candidates[p]:
                available[p] = False

        active_pools = [p for p in range(n_pools) if available[p]]
        if not active_pools:
            break

        p_idx = min(
            active_pools,
            key=lambda p: (pool_mg[p], len(pool_candidates[p]), pool_ids[p]),
        )
        cands = np.array(sorted(pool_candidates[p_idx]), dtype=int)
        trial_profiles = pool_profiles[p_idx][np.newaxis, :] + rrh_profiles_mb[cands]
        trial_peaks = trial_profiles.max(axis=1)

        if max_pool_capacity_mb is not None:
            valid = trial_peaks <= max_pool_capacity_mb + cap_tol
            if not np.any(valid):
                available[p_idx] = False
                continue
            cands = cands[valid]
            trial_peaks = trial_peaks[valid]

        trial_sum_peaks = pool_sum_peaks[p_idx] + rrh_peaks[cands]
        trial_mgs = np.divide(
            trial_sum_peaks,
            trial_peaks,
            out=np.zeros_like(trial_sum_peaks),
            where=trial_peaks > 0.0,
        )
        cand_dists = distance_matrix_km[cands, p_idx]

        best_pos = max(
            range(len(cands)),
            key=lambda idx: (
                round(float(trial_mgs[idx]), 12),
                -round(float(cand_dists[idx]), 9),
                float(rrh_peaks[cands[idx]]),
                -cands[idx],
            ),
        )
        best_rrh = int(cands[best_pos])
        best_mg = float(trial_mgs[best_pos])

        improves = (pool_counts[p_idx] == 0) or (best_mg > pool_mg[p_idx] + 1e-12)
        if improves:
            _commit(best_rrh, p_idx, "mg_improve")
            remaining.remove(best_rrh)
        else:
            available[p_idx] = False

    # Phase 4: fallback assignment for any remaining RRHs (Fig. 3.8 bottom branch).
    if remaining:
        def _fallback_key(r_idx):
            feasible_p = np.flatnonzero(feasible_mask[r_idx])
            n_cap = sum(1 for p in feasible_p if _fits_capacity(int(p), r_idx))
            min_d = float(distance_matrix_km[r_idx, feasible_p].min())
            return (n_cap, -float(rrh_peaks[r_idx]), min_d, rrh_ids[r_idx])

        ordered_remaining = sorted(remaining, key=_fallback_key)
        for r_idx in ordered_remaining:
            feasible_p = [
                int(p)
                for p in np.flatnonzero(feasible_mask[r_idx])
                if _fits_capacity(int(p), r_idx)
            ]
            if not feasible_p:
                status[r_idx] = UNSERVED_CAPACITY
                stage[r_idx] = UNSERVED_CAPACITY
                continue

            p_arr = np.array(feasible_p, dtype=int)
            trial_profiles = pool_profiles[p_arr] + rrh_profiles_mb[r_idx][np.newaxis, :]
            trial_peaks = trial_profiles.max(axis=1)
            trial_sum_peaks = pool_sum_peaks[p_arr] + rrh_peaks[r_idx]
            trial_mgs = np.divide(
                trial_sum_peaks,
                trial_peaks,
                out=np.zeros_like(trial_sum_peaks),
                where=trial_peaks > 0.0,
            )
            p_dists = distance_matrix_km[r_idx, p_arr]
            best_pos = max(
                range(len(p_arr)),
                key=lambda idx: (
                    round(float(trial_mgs[idx]), 12),
                    -float(trial_peaks[idx]),
                    -round(float(p_dists[idx]), 9),
                    pool_ids[p_arr[idx]],
                ),
            )
            _commit(r_idx, int(p_arr[best_pos]), "mg_fallback")

    assigned_pools = [
        pool_ids[idx] if idx >= 0 else "" for idx in assigned_pool_idx
    ]
    assigned_distances = [
        float(distance_matrix_km[r_idx, assigned_pool_idx[r_idx]])
        if assigned_pool_idx[r_idx] >= 0
        else math.nan
        for r_idx in range(n_rrhs)
    ]
    feasible_counts = feasible_mask.sum(axis=1).astype(int)

    assignment_df = pd.DataFrame({
        "rrh_id": rrh_ids,
        "assigned_bbu_pool": assigned_pools,
        "assigned_distance_km": assigned_distances,
        "num_connectable_bbu_pools": feasible_counts,
        "service_status": status,
        "assignment_stage": stage,
        "assignment_order": order,
    })

    served_mask = assigned_pool_idx >= 0
    served_sum_peaks = float(rrh_peaks[served_mask].sum())
    global_mg = compute_network_multiplexing_gain(served_sum_peaks, pool_profiles)

    stats = {
        "total_rrhs": n_rrhs,
        "served_rrhs": int(served_mask.sum()),
        "unserved_distance_rrhs": sum(1 for s in status if s == UNSERVED_DISTANCE),
        "unserved_capacity_rrhs": sum(1 for s in status if s == UNSERVED_CAPACITY),
        "global_multiplexing_gain": global_mg,
        "sum_served_rrh_peaks_mb": served_sum_peaks,
        "sum_pool_peaks_mb": float(pool_profiles.max(axis=1).sum()),
        "pool_sum_rrh_peaks_mb": pool_sum_peaks,
    }
    return assignment_df, pool_profiles, stats


def _attach_pool_area_metadata(assignment_df, pool_locations):
    """Add assigned_bbu_area_id and cross_area_assigned_link (matching cmp_02 schema)."""
    df = assignment_df.copy()
    area_map = dict(
        zip(
            pool_locations["bbu_pool"].astype(str),
            pool_locations["bbu_area_id"].astype(int),
        )
    )
    assigned_areas = df["assigned_bbu_pool"].astype(str).map(area_map)
    df["assigned_bbu_area_id"] = assigned_areas.astype("Int64")
    if "rrh_area_id" in df.columns:
        df["cross_area_assigned_link"] = (
            assigned_areas.notna()
            & (assigned_areas.fillna(-1).astype(int) != df["rrh_area_id"].astype(int))
        )
    else:
        df["cross_area_assigned_link"] = False
    return df


def _assert_distance_limits(assignment_df, label):
    served = assignment_df.loc[assignment_df["service_status"] == SERVED_STATUS]
    if served.empty:
        return
    if served[["assigned_distance_km", "distance_limit_km"]].isna().any().any():
        raise ValueError(f"{label} has missing assigned distance or area limit.")
    violations = (
        served["assigned_distance_km"].to_numpy(dtype=float)
        > served["distance_limit_km"].to_numpy(dtype=float) + 1e-9
    )
    if violations.any():
        raise ValueError(
            f"{label} violates {int(violations.sum())} area distance limit(s)."
        )


def evaluate_assignment_mg(
    assignments,
    profile_data,
    pool_locations,
    peak_index,
    pool_count,
    strategy,
):
    """Compute Multiplexing Gain, balance, and distance metrics for an assignment."""
    pools_ord = (
        pool_locations.copy()
        .assign(bbu_pool=lambda d: d["bbu_pool"].astype(str))
    )
    pools_ord = (
        pools_ord.assign(_sort_key=pools_ord["bbu_pool"].map(_pool_sort_key))
        .sort_values("_sort_key")
        .drop(columns="_sort_key")
        .reset_index(drop=True)
    )
    pool_ids = pools_ord["bbu_pool"].tolist()

    df = assignments.copy()
    df["rrh_id"] = df["rrh_id"].astype(str)
    if "service_status" not in df.columns:
        df["service_status"] = np.where(
            df["assigned_bbu_pool"].fillna("").astype(str).str.len() > 0,
            SERVED_STATUS,
            UNSERVED_DISTANCE,
        )

    prof = profile_data.copy()
    prof["rrh_id"] = prof["rrh_id"].astype(str)
    prof["rrh_peak_mb"] = prof[list(TRAFFIC_COLUMNS)].max(axis=1)

    merged = df.merge(
        prof[["rrh_id", "traffic_category", "rrh_peak_mb", *TRAFFIC_COLUMNS]],
        on="rrh_id",
        how="inner",
        validate="one_to_one",
    )
    served = merged.loc[merged["service_status"] == SERVED_STATUS].copy()
    served["assigned_bbu_pool"] = served["assigned_bbu_pool"].astype(str)

    pool_profiles = (
        served.groupby("assigned_bbu_pool")[list(TRAFFIC_COLUMNS)]
        .sum()
        .reindex(pool_ids, fill_value=0.0)
    )
    pool_profiles_arr = pool_profiles.to_numpy(dtype=float)
    pool_peaks_mb = pool_profiles_arr.max(axis=1)
    pool_sum_rrh_peaks_mb = (
        served.groupby("assigned_bbu_pool")["rrh_peak_mb"]
        .sum()
        .reindex(pool_ids, fill_value=0.0)
        .to_numpy(dtype=float)
    )
    pool_counts = (
        served.groupby("assigned_bbu_pool")
        .size()
        .reindex(pool_ids, fill_value=0)
        .to_numpy(dtype=int)
    )
    pool_mgs = np.where(
        (pool_counts > 0) & (pool_peaks_mb > 0),
        np.divide(
            pool_sum_rrh_peaks_mb,
            pool_peaks_mb,
            out=np.full(len(pool_ids), np.nan),
            where=pool_peaks_mb > 0,
        ),
        np.nan,
    )

    peak_col = TRAFFIC_COLUMNS[peak_index]
    pool_at_global_peak_mb = pool_profiles[peak_col].to_numpy(dtype=float)
    mean_at_global_peak = float(pool_at_global_peak_mb.mean())
    std_at_global_peak = float(pool_at_global_peak_mb.std(ddof=0))
    peak_cv_pct = (
        std_at_global_peak / mean_at_global_peak * 100.0
        if mean_at_global_peak > 0
        else 0.0
    )

    slot_means = pool_profiles_arr.mean(axis=0)
    slot_stds = pool_profiles_arr.std(axis=0)
    cv_by_slot = (
        np.divide(slot_stds, slot_means, out=np.zeros_like(slot_stds), where=slot_means > 0)
        * 100.0
    )

    sum_served_rrh_peaks_mb = float(served["rrh_peak_mb"].sum())
    global_mg = compute_network_multiplexing_gain(
        sum_served_rrh_peaks_mb, pool_profiles_arr
    )
    valid_mgs = pool_mgs[~np.isnan(pool_mgs)]
    served_distances = served["assigned_distance_km"].to_numpy(dtype=float)
    capacity_reduction_pct = (
        (1.0 - 1.0 / global_mg) * 100.0
        if math.isfinite(global_mg) and global_mg > 0
        else math.nan
    )

    pool_mean_dist = (
        served.groupby("assigned_bbu_pool")["assigned_distance_km"]
        .mean()
        .reindex(pool_ids)
        .to_numpy(dtype=float)
    )
    pool_metrics = pd.DataFrame({
        "pool_count": pool_count,
        "scenario": strategy,
        "assigned_bbu_pool": pool_ids,
        "bbu_area_id": pools_ord["bbu_area_id"].astype(int).to_numpy()
        if "bbu_area_id" in pools_ord.columns
        else np.nan,
        "bbu_area": pools_ord["bbu_area"].to_numpy()
        if "bbu_area" in pools_ord.columns
        else "",
        "rrh_site_id": pools_ord["rrh_site_id"].to_numpy()
        if "rrh_site_id" in pools_ord.columns
        else "",
        "latitude": pools_ord["latitude"].to_numpy(dtype=float)
        if "latitude" in pools_ord.columns
        else np.nan,
        "longitude": pools_ord["longitude"].to_numpy(dtype=float)
        if "longitude" in pools_ord.columns
        else np.nan,
        "easting_m": pools_ord["easting_m"].to_numpy(dtype=float)
        if "easting_m" in pools_ord.columns
        else np.nan,
        "northing_m": pools_ord["northing_m"].to_numpy(dtype=float)
        if "northing_m" in pools_ord.columns
        else np.nan,
        "rrh_count": pool_counts,
        "sum_rrh_peaks_gb_per_10min": pool_sum_rrh_peaks_mb / 1000.0,
        "pool_peak_gb_per_10min": pool_peaks_mb / 1000.0,
        "traffic_at_global_peak_gb_per_10min": pool_at_global_peak_mb / 1000.0,
        "multiplexing_gain": pool_mgs,
        "mean_assigned_distance_km": pool_mean_dist,
    })

    summary = {
        "pool_count": pool_count,
        "scenario": strategy,
        "peak_time": TIME_LABELS[peak_index],
        "total_rrhs": len(df),
        "served_rrhs": int(len(served)),
        "unserved_distance_rrhs": int((df["service_status"] == UNSERVED_DISTANCE).sum()),
        "unserved_capacity_rrhs": int((df["service_status"] == UNSERVED_CAPACITY).sum()),
        "active_pools": int((pool_counts > 0).sum()),
        "global_multiplexing_gain": global_mg,
        "capacity_reduction_pct": capacity_reduction_pct,
        "mean_pool_multiplexing_gain": float(valid_mgs.mean()) if len(valid_mgs) else math.nan,
        "std_pool_multiplexing_gain": float(valid_mgs.std(ddof=0)) if len(valid_mgs) else math.nan,
        "min_pool_multiplexing_gain": float(valid_mgs.min()) if len(valid_mgs) else math.nan,
        "max_pool_multiplexing_gain": float(valid_mgs.max()) if len(valid_mgs) else math.nan,
        "sum_rrh_peaks_gb_per_10min": sum_served_rrh_peaks_mb / 1000.0,
        "sum_pool_peaks_gb_per_10min": float(pool_peaks_mb.sum() / 1000.0),
        "mean_pool_peak_gb_per_10min": float(pool_peaks_mb.mean() / 1000.0),
        "max_pool_peak_gb_per_10min": float(pool_peaks_mb.max() / 1000.0),
        "min_pool_peak_gb_per_10min": float(pool_peaks_mb.min() / 1000.0),
        "peak_traffic_cv_pct": peak_cv_pct,
        "mean_daily_traffic_cv_pct": float(cv_by_slot.mean()),
        "max_daily_traffic_cv_pct": float(cv_by_slot.max()),
        "mean_rrhs_per_pool": float(pool_counts.mean()),
        "std_rrhs_per_pool": float(pool_counts.std(ddof=0)),
        "mean_distance_km": float(served_distances.mean()) if len(served_distances) else math.nan,
        "max_distance_km": float(served_distances.max()) if len(served_distances) else math.nan,
        "cross_area_links": int(served["cross_area_assigned_link"].sum())
        if "cross_area_assigned_link" in served.columns
        else 0,
    }
    pool_profiles_out = pool_profiles.reset_index()
    pool_profiles_out.insert(0, "scenario", strategy)
    pool_profiles_out.insert(0, "pool_count", pool_count)
    return summary, pool_metrics, pool_profiles_out


def relocate_pools_for_multiplexing_gain(
    scenario_sites,
    area_metadata,
    initial_layout,
    profile_data,
    max_pool_capacity_mb=None,
    max_sweeps=3,
):
    """Search existing RRH sites within each area to maximize global Multiplexing Gain.

    Returns (assignment_df, relocated_layout_with_deltas, search_history_df).
    """
    if max_sweeps < 0:
        raise ValueError("max_sweeps must be non-negative.")

    merged, layout, _, _ = build_area_feasible_table(
        scenario_sites, area_metadata, initial_layout
    )
    rrh_ids = merged["rrh_id"].astype(str).tolist()
    limits_km = merged["distance_limit_km"].to_numpy(dtype=float)

    prof = profile_data.set_index("rrh_id").loc[rrh_ids, list(TRAFFIC_COLUMNS)]
    rrh_profiles_mb = prof.to_numpy(dtype=float)

    cand_cols = ["rrh_id", "rrh_area_id", "rrh_area", "latitude", "longitude"]
    if "site_id" in merged.columns:
        cand_cols.append("site_id")
    candidates = merged[cand_cols].copy()
    if "site_id" not in candidates.columns:
        candidates["site_id"] = ""
    cand_xy = _project_lon_lat(candidates["longitude"], candidates["latitude"])
    candidates["easting_m"] = cand_xy[:, 0]
    candidates["northing_m"] = cand_xy[:, 1]
    candidates = candidates.sort_values("rrh_id").reset_index(drop=True)

    rrh_xy = _project_lon_lat(merged["longitude"], merged["latitude"])
    site_xy = candidates[["easting_m", "northing_m"]].to_numpy(dtype=float)
    full_dist_km = (
        np.hypot(
            rrh_xy[:, np.newaxis, 0] - site_xy[np.newaxis, :, 0],
            rrh_xy[:, np.newaxis, 1] - site_xy[np.newaxis, :, 1],
        )
        / 1000.0
    )

    pool_ids = layout["bbu_pool"].astype(str).tolist()
    pool_areas = layout["bbu_area_id"].to_numpy(dtype=int)
    cand_areas = candidates["rrh_area_id"].to_numpy(dtype=int)
    cand_rrh_ids = candidates["rrh_id"].astype(str).to_numpy()
    cand_site_ids = candidates["site_id"].fillna("").astype(str).to_numpy()
    cand_lats = candidates["latitude"].to_numpy(dtype=float)
    cand_lons = candidates["longitude"].to_numpy(dtype=float)

    # Map initial pool positions to exact host RRH in the same area
    # (prefer matching site_id when coordinates are co-located).
    initial_pos = []
    used = set()
    has_layout_site_id = "site_id" in layout.columns
    for row in layout.itertuples(index=False):
        eligible = np.flatnonzero(cand_areas == int(row.bbu_area_id))
        dists = np.hypot(
            site_xy[eligible, 0] - float(row.easting_m),
            site_xy[eligible, 1] - float(row.northing_m),
        )
        row_site = str(getattr(row, "site_id", "") or "") if has_layout_site_id else ""
        if row_site:
            tie_break = np.where(cand_site_ids[eligible] == row_site, 0, 1)
        else:
            tie_break = np.zeros(len(eligible), dtype=int)
        order = np.lexsort((tie_break, np.round(dists, 6)))
        chosen = next(
            int(eligible[idx])
            for idx in order
            if int(eligible[idx]) not in used
        )
        initial_pos.append(chosen)
        used.add(chosen)
    initial_pos = np.asarray(initial_pos, dtype=int)
    current_pos = initial_pos.copy()

    def _eval_positions(pos):
        d_mat = full_dist_km[:, pos]
        f_mask = d_mat <= limits_km[:, np.newaxis] + 1e-9
        if (f_mask.sum(axis=1) == 0).any():
            return None
        assign_df, p_profs, stats = balance_by_multiplexing_gain(
            rrh_ids,
            pool_ids,
            d_mat,
            f_mask,
            rrh_profiles_mb,
            max_pool_capacity_mb=max_pool_capacity_mb,
        )
        served_dists = assign_df.loc[
            assign_df["service_status"] == SERVED_STATUS, "assigned_distance_km"
        ]
        mean_dist = float(served_dists.mean()) if len(served_dists) else math.inf
        g_mg = float(stats["global_multiplexing_gain"])
        mg_key = round(g_mg, 9) if math.isfinite(g_mg) else -math.inf
        score = (stats["served_rrhs"], mg_key, -mean_dist)
        return assign_df, p_profs, stats, score, mean_dist

    initial_eval = _eval_positions(current_pos)
    if initial_eval is None:
        raise ValueError("Initial pool positions leave RRHs uncovered.")
    best_eval = initial_eval

    last_moved_sweep = np.zeros(len(pool_ids), dtype=int)
    history_rows = [{
        "pool_count": len(pool_ids),
        "sweep": 0,
        "step": 0,
        "bbu_pool": "",
        "bbu_area_id": pd.NA,
        "from_rrh_site_id": "",
        "to_rrh_site_id": "",
        "move_distance_km": 0.0,
        "cumulative_movement_from_fixed_km": 0.0,
        "served_rrhs": int(best_eval[2]["served_rrhs"]),
        "global_multiplexing_gain": float(best_eval[2]["global_multiplexing_gain"]),
        "mg_gain_delta": 0.0,
        "mean_distance_km": float(best_eval[4]),
    }]
    step_counter = 0

    for sweep in range(1, max_sweeps + 1):
        improved = False
        pool_profs_arr = best_eval[1]
        pool_order = np.argsort([
            compute_pool_multiplexing_gain(
                float(best_eval[2]["pool_sum_rrh_peaks_mb"][p]),
                pool_profs_arr[p],
            )
            for p in range(len(pool_ids))
        ])

        for p_idx in pool_order:
            occupied = set(current_pos.tolist())
            area_cands = np.flatnonzero(cand_areas == pool_areas[p_idx])
            orig_cand = int(current_pos[p_idx])
            best_cand = orig_cand
            best_pool_eval = best_eval

            for cand_idx in area_cands:
                cand_idx = int(cand_idx)
                if cand_idx == orig_cand or cand_idx in occupied:
                    continue
                trial_pos = current_pos.copy()
                trial_pos[p_idx] = cand_idx
                if (
                    full_dist_km[:, trial_pos] <= limits_km[:, np.newaxis] + 1e-9
                ).sum(axis=1).min() == 0:
                    continue
                trial_eval = _eval_positions(trial_pos)
                if trial_eval is not None and trial_eval[3] > best_pool_eval[3]:
                    best_pool_eval = trial_eval
                    best_cand = cand_idx

            if best_cand != orig_cand:
                prev_mg = float(best_eval[2]["global_multiplexing_gain"])
                new_mg = float(best_pool_eval[2]["global_multiplexing_gain"])
                move_km = float(
                    np.hypot(
                        site_xy[best_cand, 0] - site_xy[orig_cand, 0],
                        site_xy[best_cand, 1] - site_xy[orig_cand, 1],
                    )
                    / 1000.0
                )
                cum_move_km = float(
                    np.hypot(
                        site_xy[best_cand, 0] - site_xy[initial_pos[p_idx], 0],
                        site_xy[best_cand, 1] - site_xy[initial_pos[p_idx], 1],
                    )
                    / 1000.0
                )
                current_pos[p_idx] = best_cand
                best_eval = best_pool_eval
                last_moved_sweep[p_idx] = sweep
                improved = True
                step_counter += 1
                history_rows.append({
                    "pool_count": len(pool_ids),
                    "sweep": sweep,
                    "step": step_counter,
                    "bbu_pool": pool_ids[p_idx],
                    "bbu_area_id": int(pool_areas[p_idx]),
                    "from_rrh_site_id": str(cand_rrh_ids[orig_cand]),
                    "to_rrh_site_id": str(cand_rrh_ids[best_cand]),
                    "move_distance_km": move_km,
                    "cumulative_movement_from_fixed_km": cum_move_km,
                    "served_rrhs": int(best_eval[2]["served_rrhs"]),
                    "global_multiplexing_gain": new_mg,
                    "mg_gain_delta": (
                        new_mg - prev_mg
                        if math.isfinite(new_mg) and math.isfinite(prev_mg)
                        else math.nan
                    ),
                    "mean_distance_km": float(best_eval[4]),
                })
        if not improved:
            break

    init_assign_df, init_pool_profs, init_stats = (
        initial_eval[0],
        initial_eval[1],
        initial_eval[2],
    )
    rel_assign_df, rel_pool_profs, rel_stats = (
        best_eval[0],
        best_eval[1],
        best_eval[2],
    )

    def _pool_summary_arrays(assign_df, p_profs, stats):
        served = assign_df.loc[assign_df["service_status"] == SERVED_STATUS]
        counts = (
            served.groupby("assigned_bbu_pool")
            .size()
            .reindex(pool_ids, fill_value=0)
            .to_numpy(dtype=int)
        )
        mean_dists = (
            served.groupby("assigned_bbu_pool")["assigned_distance_km"]
            .mean()
            .reindex(pool_ids)
            .to_numpy(dtype=float)
        )
        peaks_gb = p_profs.max(axis=1) / 1000.0
        mgs = np.array([
            compute_pool_multiplexing_gain(
                float(stats["pool_sum_rrh_peaks_mb"][p]), p_profs[p]
            )
            if counts[p] > 0 and peaks_gb[p] > 0
            else math.nan
            for p in range(len(pool_ids))
        ], dtype=float)
        return counts, mean_dists, peaks_gb, mgs

    init_cnt, init_mdist, init_pk, init_mg = _pool_summary_arrays(
        init_assign_df, init_pool_profs, init_stats
    )
    rel_cnt, rel_mdist, rel_pk, rel_mg = _pool_summary_arrays(
        rel_assign_df, rel_pool_profs, rel_stats
    )

    init_east = site_xy[initial_pos, 0]
    init_north = site_xy[initial_pos, 1]
    rel_east = site_xy[current_pos, 0]
    rel_north = site_xy[current_pos, 1]
    delta_east = rel_east - init_east
    delta_north = rel_north - init_north
    move_from_fixed_km = np.hypot(delta_east, delta_north) / 1000.0

    relocated_layout = pd.DataFrame({
        "pool_count": len(pool_ids),
        "bbu_pool": pool_ids,
        "bbu_area_id": pool_areas,
        "bbu_area": layout["bbu_area"].to_numpy()
        if "bbu_area" in layout.columns
        else "",
        "initial_rrh_site_id": cand_rrh_ids[initial_pos],
        "initial_site_id": cand_site_ids[initial_pos],
        "initial_latitude": cand_lats[initial_pos],
        "initial_longitude": cand_lons[initial_pos],
        "initial_easting_m": init_east,
        "initial_northing_m": init_north,
        "rrh_site_id": cand_rrh_ids[current_pos],
        "site_id": cand_site_ids[current_pos],
        "latitude": cand_lats[current_pos],
        "longitude": cand_lons[current_pos],
        "easting_m": rel_east,
        "northing_m": rel_north,
        "delta_easting_m": delta_east,
        "delta_northing_m": delta_north,
        "movement_from_fixed_km": move_from_fixed_km,
        "moved": current_pos != initial_pos,
        "last_moved_sweep": last_moved_sweep,
        "initial_rrh_count": init_cnt,
        "relocated_rrh_count": rel_cnt,
        "initial_multiplexing_gain": init_mg,
        "relocated_multiplexing_gain": rel_mg,
        "mg_delta": rel_mg - init_mg,
        "initial_pool_peak_gb_per_10min": init_pk,
        "relocated_pool_peak_gb_per_10min": rel_pk,
        "initial_mean_distance_km": init_mdist,
        "relocated_mean_distance_km": rel_mdist,
    })

    assign_df = rel_assign_df.merge(
        merged[["rrh_id", "rrh_area_id", "rrh_area", "distance_limit_km"]],
        on="rrh_id",
        how="left",
        validate="one_to_one",
    )
    assign_df = _attach_pool_area_metadata(assign_df, relocated_layout)
    history_df = pd.DataFrame(history_rows)
    return assign_df, relocated_layout, history_df


def _plot_mg_by_k(summary_df, output_file):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    sub = summary_df.loc[summary_df["scenario"] == MG_BALANCED].sort_values("pool_count")
    axes[0].plot(
        sub["pool_count"],
        sub["global_multiplexing_gain"],
        marker="o",
        linewidth=2,
        color=STRATEGY_COLORS[MG_BALANCED],
        label=MG_BALANCED,
    )
    axes[1].plot(
        sub["pool_count"],
        sub["capacity_reduction_pct"],
        marker="s",
        linewidth=2,
        color=STRATEGY_COLORS[MG_BALANCED],
        label=MG_BALANCED,
    )
    axes[0].set_title("Global Network Multiplexing Gain ($G_{mux}$)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Number of BBU pools (K)")
    axes[0].set_ylabel("Global Multiplexing Gain ($G_{mux}$)")
    axes[0].set_xticks(sub["pool_count"].tolist())
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Implied Peak-Capacity Savings (1 - 1/$G_{mux}$)", loc="left", fontweight="bold")
    axes[1].set_ylabel("Peak capacity reduction (%)")
    axes[1].set_xlabel("Number of BBU pools (K)")
    axes[1].set_xticks(sub["pool_count"].tolist())
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=True, facecolor="white", fontsize=8)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def _plot_pool_mg_bars(pool_metrics_df, pool_count, title, output_file):
    sub = pool_metrics_df.loc[pool_metrics_df["pool_count"] == pool_count].copy()
    strategies = list(dict.fromkeys(sub["scenario"]))
    pool_ids = sorted(sub["assigned_bbu_pool"].unique(), key=_pool_sort_key)
    positions = np.arange(len(pool_ids))
    width = 0.8 / max(1, len(strategies))

    figure, axis = plt.subplots(figsize=(max(16, pool_count * 0.48), 6.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    for idx, strategy in enumerate(strategies):
        sel = (
            sub.loc[sub["scenario"] == strategy]
            .set_index("assigned_bbu_pool")
            .reindex(pool_ids)
        )
        offset = (idx - (len(strategies) - 1) / 2.0) * width
        axis.bar(
            positions + offset,
            sel["multiplexing_gain"].fillna(0.0),
            width,
            color=STRATEGY_COLORS.get(strategy, "#555555"),
            alpha=0.88,
            label=strategy,
        )
    axis.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0)
    axis.set_xticks(positions, pool_ids, rotation=90, fontsize=8)
    axis.set_ylabel("Per-pool Multiplexing Gain ($G_{mux,p}$)")
    axis.set_xlabel("BBU pool ID")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=True, facecolor="white", fontsize=8)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def _plot_fixed_vs_relocated(summary_k, pool_count, output_file):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    labels = summary_k["scenario"].tolist()
    colors = [STRATEGY_COLORS.get(lbl, "#555555") for lbl in labels]
    x = np.arange(len(labels))

    axes[0].bar(x, summary_k["global_multiplexing_gain"], color=colors, alpha=0.88)
    axes[0].axhline(1.0, color="#333333", linestyle=":", linewidth=1)
    axes[0].set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Global Multiplexing Gain ($G_{mux}$)")
    axes[0].set_title(
        f"K={pool_count} Fixed vs MG-Relocated: Global MG",
        loc="left",
        fontweight="bold",
    )
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, summary_k["peak_traffic_cv_pct"], color=colors, alpha=0.88)
    axes[1].set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Peak-hour traffic CV (%)")
    axes[1].set_title(
        f"K={pool_count} Fixed vs MG-Relocated: Peak Traffic CV",
        loc="left",
        fontweight="bold",
    )
    axes[1].grid(axis="y", alpha=0.25)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def _plot_pool_relocation_map(
    scenario_sites,
    relocated_layout,
    summary_k,
    pool_count,
    boundary_file,
    output_file,
):
    """Plot coordinate shifts from initial 2a positions to MG-relocated 2b positions."""
    figure, axis = plt.subplots(figsize=(13.5, 10.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:25831", always_xy=True)
    boundary_groups = _read_kml_boundary_groups(boundary_file)
    legend_handles = []

    for area_idx, group in enumerate(boundary_groups):
        color = AREA_COLORS[area_idx % len(AREA_COLORS)]
        for ring in group["outer"]:
            ex, ny = transformer.transform(ring[:, 0], ring[:, 1])
            axis.plot(
                np.asarray(ex) / 1000.0,
                np.asarray(ny) / 1000.0,
                color=color,
                linewidth=1.5,
                zorder=0,
            )
        for hole in group["holes"]:
            ex, ny = transformer.transform(hole[:, 0], hole[:, 1])
            axis.plot(
                np.asarray(ex) / 1000.0,
                np.asarray(ny) / 1000.0,
                color=color,
                linewidth=1.0,
                linestyle=":",
                zorder=0,
            )
        legend_handles.append(
            Line2D(
                [0], [0], color=color, linewidth=1.5,
                label=f"Boundary: {group['name']}",
            )
        )

    rrh_ex, rrh_ny = transformer.transform(
        scenario_sites["longitude"].to_numpy(dtype=float),
        scenario_sites["latitude"].to_numpy(dtype=float),
    )
    axis.scatter(
        np.asarray(rrh_ex) / 1000.0,
        np.asarray(rrh_ny) / 1000.0,
        color="#94a3b8",
        s=10,
        alpha=0.55,
        edgecolors="none",
        rasterized=True,
        zorder=1,
    )

    stationary = relocated_layout.loc[~relocated_layout["moved"]]
    moved = relocated_layout.loc[relocated_layout["moved"]]

    if not stationary.empty:
        axis.scatter(
            stationary["easting_m"] / 1000.0,
            stationary["northing_m"] / 1000.0,
            marker="o",
            s=70,
            facecolor="#475569",
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        for row in stationary.itertuples(index=False):
            short = str(row.bbu_pool).replace("BBU_", "B")
            axis.annotate(
                short,
                (row.easting_m / 1000.0, row.northing_m / 1000.0),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=6.5,
                color="#475569",
                alpha=0.85,
                zorder=4,
            )

    if not moved.empty:
        axis.scatter(
            moved["initial_easting_m"] / 1000.0,
            moved["initial_northing_m"] / 1000.0,
            marker="x",
            s=85,
            color="#2878b5",
            linewidth=1.8,
            zorder=4,
        )
        axis.scatter(
            moved["easting_m"] / 1000.0,
            moved["northing_m"] / 1000.0,
            marker="*",
            s=210,
            facecolor=STRATEGY_COLORS[RELOCATED_FOR_MG],
            edgecolor="white",
            linewidth=0.7,
            zorder=6,
        )
        for row in moved.itertuples(index=False):
            x0, y0 = row.initial_easting_m / 1000.0, row.initial_northing_m / 1000.0
            x1, y1 = row.easting_m / 1000.0, row.northing_m / 1000.0
            axis.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "mutation_scale": 9,
                    "color": STRATEGY_COLORS[RELOCATED_FOR_MG],
                    "linewidth": 1.35,
                    "alpha": 0.85,
                    "shrinkA": 4,
                    "shrinkB": 6,
                },
                zorder=5,
            )
            short = str(row.bbu_pool).replace("BBU_", "B")
            axis.annotate(
                #f"{short} ({row.movement_from_fixed_km:.2f} km)",
                short,
                (x1, y1),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color="#7f1d1d",
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.86,
                },
                zorder=7,
            )

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#94a3b8",
               markeredgecolor="none", markersize=5, label="RRHs (candidate sites)"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#475569",
               markeredgecolor="white", markersize=7, label=f"Unmoved pool (n={len(stationary)})"),
        Line2D([0], [0], marker="x", linestyle="none",
               markeredgecolor="#2878b5", markeredgewidth=1.8,
               markersize=9, label=f"Initial position (n={len(moved)} moved)"),
        Line2D([0], [0], marker="*", linestyle="none",
               markerfacecolor=STRATEGY_COLORS[RELOCATED_FOR_MG],
               markeredgecolor="white", markersize=11, label="Relocated position (MG-opt)"),
        Line2D([0], [0], color=STRATEGY_COLORS[RELOCATED_FOR_MG], linewidth=1.4,
               label="Pool displacement vector"),
    ] + legend_handles

    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.06)
    axis.grid(color="#b8c0c8", linestyle="--", linewidth=0.6, alpha=0.45)
    axis.set_xlabel("Easting (km, EPSG:25831)")
    axis.set_ylabel("Northing (km, EPSG:25831)")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.legend(
        handles=legend_handles,
        loc="best",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.5,
    )

    mg_2a = float(summary_k.loc[summary_k["scenario"] == MG_BALANCED, "global_multiplexing_gain"].iloc[0])
    mg_2b = float(summary_k.loc[summary_k["scenario"] == RELOCATED_FOR_MG, "global_multiplexing_gain"].iloc[0])
    reassigned = int(summary_k.loc[summary_k["scenario"] == RELOCATED_FOR_MG, "rrhs_reassigned_vs_fixed"].iloc[0])
    total_rrhs = int(summary_k.loc[summary_k["scenario"] == RELOCATED_FOR_MG, "total_rrhs"].iloc[0])
    mean_shift = float(moved["movement_from_fixed_km"].mean()) if not moved.empty else 0.0
    max_shift = float(moved["movement_from_fixed_km"].max()) if not moved.empty else 0.0

    figure.suptitle(
        f"BBU Pool Coordinate Relocation for Multiplexing Gain (K={pool_count})",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    #axis.set_title(
    #    f"Moved: {len(moved)}/{pool_count} pools | "
    #    f"Mean shift (moved): {mean_shift:.2f} km (max {max_shift:.2f} km) | "
    #    f"$G_{{mux}}$: {mg_2a:.4f} -> {mg_2b:.4f} | "
    #    f"RRHs reassigned vs 2a: {reassigned}/{total_rrhs}",
    #    loc="left",
    #    fontsize=9.5,
    #    color="#374151",
    #)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def _plot_pool_displacement_and_mg_delta(relocated_layout, pool_count, output_file):
    ordered = relocated_layout.sort_values(
        ["movement_from_fixed_km", "bbu_pool"], ascending=[False, True]
    ).reset_index(drop=True)
    positions = np.arange(len(ordered))
    pool_labels = ordered["bbu_pool"].tolist()

    figure, axes = plt.subplots(
        1, 2, figsize=(max(14, pool_count * 0.44), 5.8), constrained_layout=True
    )
    figure.patch.set_facecolor("#fbfbf8")

    bar_colors = [
        STRATEGY_COLORS[RELOCATED_FOR_MG] if m else "#cbd5e1"
        for m in ordered["moved"]
    ]
    axes[0].bar(positions, ordered["movement_from_fixed_km"], color=bar_colors, edgecolor="white", linewidth=0.4)
    axes[0].set_xticks(positions, pool_labels, rotation=90, fontsize=7.5)
    axes[0].set_ylabel("Displacement from 2a position (km)")
    axes[0].set_xlabel("BBU pool ID (sorted by shift)")
    axes[0].set_title(f"Pool Coordinate Displacement (K={pool_count})", loc="left", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    mg_delta = ordered["mg_delta"].fillna(0.0).to_numpy(dtype=float)
    delta_colors = ["#2a9d68" if d > 1e-9 else ("#c44536" if d < -1e-9 else "#94a3b8") for d in mg_delta]
    axes[1].bar(positions, mg_delta, color=delta_colors, edgecolor="white", linewidth=0.4)
    axes[1].axhline(0.0, color="#333333", linewidth=0.9)
    axes[1].set_xticks(positions, pool_labels, rotation=90, fontsize=7.5)
    axes[1].set_ylabel("$\\Delta G_{mux,p}$ (2b relocated - 2a fixed)")
    axes[1].set_xlabel("BBU pool ID (same order as left)")
    axes[1].set_title(f"Per-pool Multiplexing Gain Change (K={pool_count})", loc="left", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    for ax in axes:
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def _plot_fixed_vs_relocated_by_k(reloc_all_k_summary, output_file):
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    ks = sorted(reloc_all_k_summary["pool_count"].unique().tolist())

    for strategy in (MG_BALANCED, RELOCATED_FOR_MG):
        sub = reloc_all_k_summary.loc[
            reloc_all_k_summary["scenario"] == strategy
        ].sort_values("pool_count")
        color = STRATEGY_COLORS[strategy]
        marker = "o" if strategy == MG_BALANCED else "^"
        axes[0].plot(
            sub["pool_count"], sub["global_multiplexing_gain"],
            marker=marker, linewidth=2, color=color, label=strategy,
        )
        axes[1].plot(
            sub["pool_count"], sub["capacity_reduction_pct"],
            marker=marker, linewidth=2, color=color, label=strategy,
        )

    sub_2b = reloc_all_k_summary.loc[
        reloc_all_k_summary["scenario"] == RELOCATED_FOR_MG
    ].sort_values("pool_count")
    axes[2].bar(
        np.arange(len(sub_2b)),
        sub_2b["moved_pools"],
        color=STRATEGY_COLORS[RELOCATED_FOR_MG],
        alpha=0.85,
        label="Moved pools",
    )
    axes[2].set_xticks(np.arange(len(sub_2b)), [str(k) for k in sub_2b["pool_count"]])
    for i, row in enumerate(sub_2b.itertuples(index=False)):
        axes[2].text(
            i,
            row.moved_pools + 0.08,
            f"{int(row.moved_pools)}/{int(row.pool_count)}\n({row.mean_moved_pool_movement_km:.2f} km)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[2].set_ylim(0, max(1.0, float(sub_2b["moved_pools"].max()) * 1.35))

    axes[0].set_title("Global $G_{mux}$: 2a Fixed vs 2b Relocated", loc="left", fontweight="bold")
    axes[0].set_ylabel("Global Multiplexing Gain ($G_{mux}$)")
    axes[0].set_xticks(ks)
    axes[1].set_title("Implied Capacity Savings (1 - 1/$G_{mux}$)", loc="left", fontweight="bold")
    axes[1].set_ylabel("Peak capacity reduction (%)")
    axes[1].set_xticks(ks)
    axes[2].set_title("Relocated Pools per K (mean shift of moved)", loc="left", fontweight="bold")
    axes[2].set_ylabel("Number of pools moved")

    for ax in axes:
        ax.set_xlabel("Number of BBU pools (K)")
        ax.grid(alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(frameon=True, facecolor="white", fontsize=8)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_file


def _solve_fixed_mg_for_k(
    k,
    scenario_sites,
    prof_by_rrh,
    fixed_dir,
    cap_mb,
):
    """Run fixed-position MG balancing (2a) using RRH-count balanced pool coordinates."""
    balanced_raw = pd.read_csv(
        fixed_dir / f"rrh_assignments_rrh_count_balanced_k{k}.csv",
        dtype={"rrh_id": str},
    )
    balanced_pools = pd.read_csv(
        fixed_dir / f"bbu_rrh_counts_rrh_count_balanced_k{k}.csv",
        dtype={"bbu_pool": str},
    )
    if len(balanced_pools) != k:
        raise ValueError(
            f"Expected {k} pools in bbu_rrh_counts_rrh_count_balanced_k{k}.csv, "
            f"found {len(balanced_pools)}."
        )
    merged_meta, pools_ordered, dist_mat, f_mask = build_area_feasible_table(
        scenario_sites, balanced_raw, balanced_pools
    )
    prof_mb = prof_by_rrh.loc[
        merged_meta["rrh_id"].tolist(), list(TRAFFIC_COLUMNS)
    ].to_numpy(dtype=float)
    mg_assign, _, _ = balance_by_multiplexing_gain(
        merged_meta["rrh_id"].tolist(),
        pools_ordered["bbu_pool"].tolist(),
        dist_mat,
        f_mask,
        prof_mb,
        max_pool_capacity_mb=cap_mb,
    )
    mg_assign = mg_assign.merge(
        merged_meta[["rrh_id", "rrh_area_id", "rrh_area", "distance_limit_km"]],
        on="rrh_id",
        how="left",
        validate="one_to_one",
    )
    mg_assign = _attach_pool_area_metadata(mg_assign, pools_ordered)
    _assert_distance_limits(mg_assign, f"2a fixed MG (K={k})")
    mg_assign["pool_count"] = k
    mg_assign["scenario"] = MG_BALANCED
    return balanced_raw, balanced_pools, pools_ordered, mg_assign


def run_multiplexing_gain_experiments(
    mode="all",
    k_values=POOL_COUNTS,
    relocated_k_values=(RELOCATED_POOL_COUNT,),
    max_pool_capacity=None,
    capacity_unit="gb_per_10min",
    max_sweeps=3,
    scenario_file=DEFAULT_SCENARIO_FILE,
    schedule_file=DEFAULT_SCHEDULE_FILE,
    boundary_file=DEFAULT_BOUNDARY_FILE,
    profile_file=DEFAULT_PROFILE_FILE,
    fixed_assignments_dir=DEFAULT_FIXED_ASSIGNMENTS_DIR,
    result_dir=DEFAULT_RESULT_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Run fixed MG balancing (2a) and/or MG-optimized relocation (2b) for parameterized K."""
    k_values = _unique_ordered_ints(k_values)
    relocated_k_values = _unique_ordered_ints(relocated_k_values)
    cap_mb = capacity_to_mb_per_10min(max_pool_capacity, unit=capacity_unit)

    result_root = Path(result_dir)
    output_root = Path(output_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    fixed_dir = Path(fixed_assignments_dir)

    scenario_sites = pd.read_csv(scenario_file, dtype={"rrh_id": str})
    profile_data = load_or_build_weekday_profiles(
        scenario_sites,
        scenario_file=scenario_file,
        profile_file=profile_file,
        schedule_file=schedule_file,
        raw_load_file=result_root / "rrh_traffic_load_current_scenario.csv",
    )
    global_profile = build_global_10min_profile(profile_data)
    peak_index, _ = find_global_peak(global_profile)
    prof_by_rrh = profile_data.set_index("rrh_id")

    keep_cols_fixed = [
        "pool_count", "scenario", "rrh_id", "rrh_area_id", "rrh_area",
        "distance_limit_km", "assigned_bbu_pool", "assigned_bbu_area_id",
        "assigned_distance_km", "cross_area_assigned_link",
        "num_connectable_bbu_pools", "service_status", "assignment_stage",
        "assignment_order",
    ]
    keep_cols_reloc = keep_cols_fixed + ["changed_pool_vs_fixed"]
    results = {
        "max_pool_capacity_mb_per_10min": cap_mb,
        "peak_time": TIME_LABELS[peak_index],
    }

    # Cache 2a solves so any K requested in both 2a and 2b is solved only once.
    fixed_cache = {}

    def _get_fixed_k(k):
        if k not in fixed_cache:
            fixed_cache[k] = _solve_fixed_mg_for_k(
                k, scenario_sites, prof_by_rrh, fixed_dir, cap_mb
            )
        return fixed_cache[k]

    if mode in ("all", "fixed"):
        fixed_assignments_all = []
        fixed_pool_metrics_all = []
        fixed_pool_profiles_all = []
        fixed_summaries = []

        for k in k_values:
            _, _, pools_ordered, mg_assign = _get_fixed_k(k)
            summary, p_metrics, p_profs = evaluate_assignment_mg(
                mg_assign, profile_data, pools_ordered, peak_index, k, MG_BALANCED
            )
            fixed_summaries.append(summary)
            fixed_pool_metrics_all.append(p_metrics)
            fixed_pool_profiles_all.append(p_profs)
            fixed_assignments_all.append(mg_assign[keep_cols_fixed])

        fixed_summary_df = pd.DataFrame(fixed_summaries)
        fixed_pool_metrics_df = pd.concat(fixed_pool_metrics_all, ignore_index=True)
        fixed_assign_df = pd.concat(fixed_assignments_all, ignore_index=True)
        fixed_profs_df = pd.concat(fixed_pool_profiles_all, ignore_index=True)

        fixed_summary_df.to_csv(result_root / "fixed_mg_summary.csv", index=False)
        fixed_pool_metrics_df.to_csv(result_root / "bbu_pool_mg_metrics_fixed.csv", index=False)
        fixed_assign_df.to_csv(result_root / "rrh_assignments_fixed_mg_comparison.csv", index=False)
        fixed_profs_df.to_csv(result_root / "bbu_traffic_by_pool_10min_mg_comparison.csv", index=False)

        _plot_mg_by_k(fixed_summary_df, output_root / "multiplexing_gain_by_k.png")
        for rk in relocated_k_values:
            if rk in set(fixed_summary_df["pool_count"]):
                _plot_pool_mg_bars(
                    fixed_pool_metrics_df,
                    rk,
                    f"Per-pool Multiplexing Gain ($G_{{mux,p}}$) for Fixed BBU Pools (K={rk})",
                    output_root / f"pool_mg_comparison_fixed_k{rk}.png",
                )
        results["fixed_summary"] = fixed_summary_df
        results["fixed_pool_metrics"] = fixed_pool_metrics_df

    if mode in ("all", "relocated"):
        all_reloc_summaries = []
        all_reloc_locations = []
        reloc_by_k = {}

        for k in relocated_k_values:
            fixed_assign_raw, fixed_pools_raw, fixed_pools_ord, fixed_mg_assign = _get_fixed_k(k)
            fixed_mg_assign = fixed_mg_assign.copy()
            fixed_mg_assign["changed_pool_vs_fixed"] = False

            opt_mg_assign, opt_mg_layout, history_df = relocate_pools_for_multiplexing_gain(
                scenario_sites,
                fixed_assign_raw,
                fixed_pools_raw,
                profile_data,
                max_pool_capacity_mb=cap_mb,
                max_sweeps=max_sweeps,
            )
            _assert_distance_limits(opt_mg_assign, f"2b MG-relocated (K={k})")

            fixed_pool_map = dict(
                zip(
                    fixed_mg_assign["rrh_id"].astype(str),
                    fixed_mg_assign["assigned_bbu_pool"].astype(str),
                )
            )
            opt_mg_assign["changed_pool_vs_fixed"] = (
                opt_mg_assign["rrh_id"].astype(str).map(fixed_pool_map).fillna("")
                != opt_mg_assign["assigned_bbu_pool"].astype(str)
            )
            opt_mg_assign["pool_count"] = k
            opt_mg_assign["scenario"] = RELOCATED_FOR_MG

            opt_mg_layout.to_csv(
                result_root / f"relocated_for_mg_pool_locations_k{k}.csv",
                index=False,
            )
            history_df.to_csv(
                result_root / f"relocated_for_mg_search_history_k{k}.csv",
                index=False,
            )

            moved_mask = opt_mg_layout["moved"].to_numpy(dtype=bool)
            moved_dists = opt_mg_layout.loc[moved_mask, "movement_from_fixed_km"]
            moved_count = int(moved_mask.sum())
            mean_all_move = float(opt_mg_layout["movement_from_fixed_km"].mean())
            mean_moved_move = float(moved_dists.mean()) if moved_count else 0.0
            max_move = float(moved_dists.max()) if moved_count else 0.0
            reassigned_count = int(opt_mg_assign["changed_pool_vs_fixed"].sum())

            reloc_cases = (
                (MG_BALANCED, fixed_mg_assign, fixed_pools_ord),
                (RELOCATED_FOR_MG, opt_mg_assign, opt_mg_layout),
            )
            reloc_summaries = []
            reloc_pool_metrics = []
            reloc_assignments = []
            reloc_pool_profiles = []
            for strategy, assign_df, pool_locs in reloc_cases:
                summary, p_metrics, p_profs = evaluate_assignment_mg(
                    assign_df, profile_data, pool_locs, peak_index, k, strategy
                )
                is_reloc = strategy == RELOCATED_FOR_MG
                summary.update({
                    "moved_pools": moved_count if is_reloc else 0,
                    "moved_pools_pct": (moved_count / k * 100.0) if is_reloc else 0.0,
                    "mean_pool_movement_km": mean_all_move if is_reloc else 0.0,
                    "mean_moved_pool_movement_km": mean_moved_move if is_reloc else 0.0,
                    "max_pool_movement_km": max_move if is_reloc else 0.0,
                    "rrhs_reassigned_vs_fixed": reassigned_count if is_reloc else 0,
                })
                reloc_summaries.append(summary)
                reloc_pool_metrics.append(p_metrics)
                reloc_pool_profiles.append(p_profs)
                reloc_assignments.append(assign_df[keep_cols_reloc])

            reloc_summary_df = pd.DataFrame(reloc_summaries)
            reloc_pool_metrics_df = pd.concat(reloc_pool_metrics, ignore_index=True)
            reloc_assign_df = pd.concat(reloc_assignments, ignore_index=True)
            reloc_profs_df = pd.concat(reloc_pool_profiles, ignore_index=True)

            reloc_summary_df.to_csv(
                result_root / f"relocated_k{k}_mg_summary.csv", index=False
            )
            reloc_pool_metrics_df.to_csv(
                result_root / f"bbu_pool_mg_metrics_relocated_k{k}.csv", index=False
            )
            reloc_assign_df.to_csv(
                result_root / f"rrh_assignments_relocated_k{k}_mg_comparison.csv",
                index=False,
            )
            reloc_profs_df.to_csv(
                result_root / f"bbu_traffic_by_pool_10min_relocated_k{k}_mg_comparison.csv",
                index=False,
            )

            _plot_fixed_vs_relocated(
                reloc_summary_df,
                k,
                output_root / f"fixed_vs_relocated_mg_k{k}.png",
            )
            _plot_pool_mg_bars(
                reloc_pool_metrics_df,
                k,
                f"Per-pool Multiplexing Gain ($G_{{mux,p}}$): Fixed vs MG-Relocated (K={k})",
                output_root / f"pool_mg_comparison_relocated_k{k}.png",
            )
            _plot_pool_relocation_map(
                scenario_sites,
                opt_mg_layout,
                reloc_summary_df,
                k,
                boundary_file,
                output_root / f"pool_relocation_map_k{k}.png",
            )
            _plot_pool_displacement_and_mg_delta(
                opt_mg_layout,
                k,
                output_root / f"pool_displacement_vs_mg_k{k}.png",
            )

            all_reloc_summaries.append(reloc_summary_df)
            all_reloc_locations.append(opt_mg_layout)
            reloc_by_k[k] = {
                "summary": reloc_summary_df,
                "pool_locations": opt_mg_layout,
                "search_history": history_df,
                "pool_metrics": reloc_pool_metrics_df,
            }

        reloc_all_k_summary_df = pd.concat(all_reloc_summaries, ignore_index=True)
        reloc_all_k_locations_df = pd.concat(all_reloc_locations, ignore_index=True)
        reloc_all_k_summary_df.to_csv(
            result_root / "relocated_mg_summary_all_k.csv", index=False
        )
        reloc_all_k_locations_df.to_csv(
            result_root / "relocated_for_mg_pool_locations_all_k.csv", index=False
        )
        if len(relocated_k_values) > 1:
            _plot_fixed_vs_relocated_by_k(
                reloc_all_k_summary_df,
                output_root / "multiplexing_gain_fixed_vs_relocated_by_k.png",
            )

        results["relocated_summary"] = reloc_all_k_summary_df
        results["relocated_pool_locations"] = reloc_all_k_locations_df
        results["relocated_by_k"] = reloc_by_k

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "fixed", "relocated"),
        default="all",
        help="Run fixed MG (2a), fixed vs MG-relocated (2a vs 2b), or both (default: all).",
    )
    parser.add_argument(
        "--k-pools",
        type=int,
        nargs="+",
        default=list(POOL_COUNTS),
        help="Pool counts K to evaluate in fixed mode 2a (default: 25 30 35 40 45).",
    )
    parser.add_argument(
        "--relocated-k-pools",
        type=int,
        nargs="+",
        default=[RELOCATED_POOL_COUNT],
        help=(
            "Pool count(s) K to evaluate in MG-relocation mode 2b "
            "(default: 35; e.g., --relocated-k-pools 25 30 35 40 45)."
        ),
    )
    parser.add_argument(
        "--max-pool-capacity",
        type=float,
        default=None,
        help=(
            "Optional per-pool capacity ceiling across all 10-minute slots "
            "(default: None = infinite capacity)."
        ),
    )
    parser.add_argument(
        "--capacity-unit",
        choices=CAPACITY_UNITS,
        default="gb_per_10min",
        help="Unit for --max-pool-capacity (default: gb_per_10min).",
    )
    parser.add_argument(
        "--max-sweeps",
        type=int,
        default=3,
        help="Maximum local-search sweeps for MG-based pool relocation (default: 3).",
    )
    parser.add_argument(
        "--boundary",
        type=Path,
        default=DEFAULT_BOUNDARY_FILE,
        help="Area boundary KML for pool relocation maps (default: separated_area.kml).",
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    res = run_multiplexing_gain_experiments(
        mode=args.mode,
        k_values=tuple(args.k_pools),
        relocated_k_values=tuple(args.relocated_k_pools),
        max_pool_capacity=args.max_pool_capacity,
        capacity_unit=args.capacity_unit,
        max_sweeps=args.max_sweeps,
        boundary_file=args.boundary,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
    )
    cap_label = (
        "infinite"
        if args.max_pool_capacity is None
        else f"{args.max_pool_capacity:g} {args.capacity_unit}"
    )
    print(
        f"Multiplexing Gain Balancing complete "
        f"(capacity={cap_label}, global peak={res['peak_time']})."
    )
    if "fixed_summary" in res:
        print("\n=== FIXED POOLS MG SUMMARY (2a) ===")
        cols = [
            "pool_count", "scenario", "served_rrhs", "unserved_capacity_rrhs",
            "global_multiplexing_gain", "capacity_reduction_pct",
            "mean_pool_multiplexing_gain", "peak_traffic_cv_pct",
            "mean_distance_km", "cross_area_links",
        ]
        print(res["fixed_summary"][cols].round(4).to_string(index=False))
    if "relocated_summary" in res:
        print("\n=== FIXED VS MG-RELOCATED SUMMARY (2a vs 2b) ===")
        cols = [
            "pool_count", "scenario", "served_rrhs", "moved_pools",
            "mean_moved_pool_movement_km", "max_pool_movement_km",
            "rrhs_reassigned_vs_fixed", "global_multiplexing_gain",
            "capacity_reduction_pct", "peak_traffic_cv_pct", "mean_distance_km",
        ]
        print(res["relocated_summary"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()