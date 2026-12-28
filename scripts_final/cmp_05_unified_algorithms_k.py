#!/usr/bin/env python3
"""Unified fixed-K benchmark for all 6 BBU-RRH deployment and assignment strategies.

Strategies compared for a single fixed pool count K (--k-pool, default: 35):
  S1: Area split, nearest-pool assignment (cmp_02 distance-only layout)
  S2: Area split, RRH-count balanced (cmp_02 balanced layout)
  S3: Area split, traffic balanced (alg_03 + alg_02 on S2 layout)
  S4: Relocated (traffic-opt), traffic balanced (alg_04 helpers starting from S2 layout)
  S5: Area split, multiplexing gain balanced (alg_05 on S2 layout)
  S6: Relocated (MG-optimized), multiplexing gain balanced (alg_05 starting from S2 layout)
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from pyproj import Transformer

if __package__:
    from .alg_02_traffic_balancing_peak import (
        assign_rrhs,
        refine_traffic_assignment,
    )
    from .alg_03_traffic_balancing_area_split import (
        AREA_LIMITS_KM,
        DISTANCE_ONLY,
        RRH_COUNT_BALANCED,
        TRAFFIC_BALANCED,
        build_area_constrained_records,
    )
    from .alg_04_traffic_relocation_k35 import (
        IMPROVEMENT_TOLERANCE,
        MAX_SWEEPS as TRAFFIC_MAX_SWEEPS,
        _greedy_assignment,
        _position_ids,
        _project_coordinates,
        _refined_assignment,
        _score_assignment,
    )
    from .alg_05_multiplexing_gain_balancing import (
        AREA_COLORS,
        CAPACITY_UNITS,
        DEFAULT_BOUNDARY_FILE,
        DEFAULT_FIXED_ASSIGNMENTS_DIR,
        DEFAULT_PROFILE_FILE,
        DEFAULT_SCENARIO_FILE,
        DEFAULT_SCHEDULE_FILE,
        MG_BALANCED,
        RELOCATED_FOR_MG,
        SERVED_STATUS,
        UNSERVED_CAPACITY,
        UNSERVED_DISTANCE,
        _assert_distance_limits,
        _attach_pool_area_metadata,
        _pool_sort_key,
        _read_kml_boundary_groups,
        balance_by_multiplexing_gain,
        build_area_feasible_table,
        capacity_to_mb_per_10min,
        evaluate_assignment_mg,
        load_or_build_weekday_profiles,
        relocate_pools_for_multiplexing_gain,
    )
    from .cmp_04_realistic_weekday_traffic_analysis import (
        SAMPLES_PER_DAY,
        SAMPLES_PER_HOUR,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
        build_global_10min_profile,
        find_global_peak,
    )
else:
    from alg_02_traffic_balancing_peak import (
        assign_rrhs,
        refine_traffic_assignment,
    )
    from alg_03_traffic_balancing_area_split import (
        AREA_LIMITS_KM,
        DISTANCE_ONLY,
        RRH_COUNT_BALANCED,
        TRAFFIC_BALANCED,
        build_area_constrained_records,
    )
    from alg_04_traffic_relocation_k35 import (
        IMPROVEMENT_TOLERANCE,
        MAX_SWEEPS as TRAFFIC_MAX_SWEEPS,
        _greedy_assignment,
        _position_ids,
        _project_coordinates,
        _refined_assignment,
        _score_assignment,
    )
    from alg_05_multiplexing_gain_balancing import (
        AREA_COLORS,
        CAPACITY_UNITS,
        DEFAULT_BOUNDARY_FILE,
        DEFAULT_FIXED_ASSIGNMENTS_DIR,
        DEFAULT_PROFILE_FILE,
        DEFAULT_SCENARIO_FILE,
        DEFAULT_SCHEDULE_FILE,
        MG_BALANCED,
        RELOCATED_FOR_MG,
        SERVED_STATUS,
        UNSERVED_CAPACITY,
        UNSERVED_DISTANCE,
        _assert_distance_limits,
        _attach_pool_area_metadata,
        _pool_sort_key,
        _read_kml_boundary_groups,
        balance_by_multiplexing_gain,
        build_area_feasible_table,
        capacity_to_mb_per_10min,
        evaluate_assignment_mg,
        load_or_build_weekday_profiles,
        relocate_pools_for_multiplexing_gain,
    )
    from cmp_04_realistic_weekday_traffic_analysis import (
        SAMPLES_PER_DAY,
        SAMPLES_PER_HOUR,
        TIME_LABELS,
        TRAFFIC_COLUMNS,
        build_global_10min_profile,
        find_global_peak,
    )


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = (
    BASE_DIR / "scripts_final" / "results" / "unified_algorithms_fixed_k"
)
DEFAULT_OUTPUT_DIR = (
    BASE_DIR / "scripts_final" / "outputs" / "unified_algorithms_fixed_k"
)
DEFAULT_K_POOL = 35

TRAFFIC_RELOCATED = "Relocated (traffic-opt), traffic balanced"
STRATEGY_ORDER = (
    DISTANCE_ONLY,
    RRH_COUNT_BALANCED,
    TRAFFIC_BALANCED,
    TRAFFIC_RELOCATED,
    MG_BALANCED,
    RELOCATED_FOR_MG,
)
STRATEGY_STYLES = {
    DISTANCE_ONLY: {
        "short": "NPB", # nearest-pool bal.
        "color": "#2878b5",
        "marker": "o",
        "linestyle": "-",
    },
    RRH_COUNT_BALANCED: {
        "short": "RCB", # rrh-count bal.
        "color": "#e38b24",
        "marker": "s",
        "linestyle": "-",
    },
    TRAFFIC_BALANCED: {
        "short": "PTB-1", # traffic bal. (fixed)
        "color": "#2a9d68",
        "marker": "D",
        "linestyle": "-",
    },
    TRAFFIC_RELOCATED: {
        "short": "PTB-2", # traffic bal. (reloc.)
        "color": "#005a12",
        "marker": "^",
        "linestyle": "--",
    },
    MG_BALANCED: {
        "short": "MGB-1", # multiplexing gain bal. (fixed)
        "color": "#8c5bb7",
        "marker": "P",
        "linestyle": "-",
    },
    RELOCATED_FOR_MG: {
        "short": "MGB-2", # multiplexing gain bal. (reloc.)
        "color": "#650070",
        "marker": "*",
        "linestyle": "--",
    },
}

UNIFIED_ASSIGNMENT_COLS = [
    "pool_count",
    "scenario",
    "rrh_id",
    "rrh_area_id",
    "rrh_area",
    "distance_limit_km",
    "assigned_bbu_pool",
    "assigned_bbu_area_id",
    "assigned_distance_km",
    "cross_area_assigned_link",
    "num_connectable_bbu_pools",
    "reassigned_from_nearest",
    "changed_pool_vs_s2",
    "service_status",
    "assignment_stage",
    "assignment_order",
]


def _sort_pools(pools_df):
    return (
        pools_df.assign(
            bbu_pool=lambda d: d["bbu_pool"].astype(str),
            _sort_key=lambda d: d["bbu_pool"].map(_pool_sort_key),
        )
        .sort_values("_sort_key")
        .drop(columns="_sort_key")
        .reset_index(drop=True)
    )


def _load_cmp02_baselines(fixed_dir, k, expected_rrhs):
    fixed_root = Path(fixed_dir)
    paths = {
        "nearest_assign": fixed_root / f"rrh_assignments_nearest_pool_k{k}.csv",
        "nearest_pools": fixed_root / f"bbu_rrh_counts_nearest_pool_k{k}.csv",
        "balanced_assign": fixed_root / f"rrh_assignments_rrh_count_balanced_k{k}.csv",
        "balanced_pools": fixed_root / f"bbu_rrh_counts_rrh_count_balanced_k{k}.csv",
    }
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing cmp_02 input ({label}) for K={k}: {path}"
            )

    nearest_raw = pd.read_csv(
        paths["nearest_assign"],
        dtype={"rrh_id": str, "assigned_bbu_pool": str, "nearest_bbu_pool": str},
    )
    balanced_raw = pd.read_csv(
        paths["balanced_assign"],
        dtype={"rrh_id": str, "assigned_bbu_pool": str, "nearest_bbu_pool": str},
    )
    nearest_pools = _sort_pools(
        pd.read_csv(paths["nearest_pools"], dtype={"bbu_pool": str})
    )
    balanced_pools = _sort_pools(
        pd.read_csv(paths["balanced_pools"], dtype={"bbu_pool": str})
    )

    if len(nearest_pools) != k or len(balanced_pools) != k:
        raise ValueError(f"Expected {k} pools in both cmp_02 layouts for K={k}.")
    for label, df in (("nearest", nearest_raw), ("balanced", balanced_raw)):
        if (
            len(df) != len(expected_rrhs)
            or df["rrh_id"].duplicated().any()
            or set(df["rrh_id"]) != expected_rrhs
        ):
            raise ValueError(
                f"cmp_02 {label} assignments for K={k} do not match scenario RRHs."
            )
    return nearest_raw, nearest_pools, balanced_raw, balanced_pools


def _finalize_assignment_schema(
    df,
    pool_count,
    scenario_name,
    pool_locations,
    s2_pool_map,
    nearest_pool_map=None,
    default_stage="",
):
    out = df.copy()
    out["rrh_id"] = out["rrh_id"].astype(str)
    out["assigned_bbu_pool"] = out["assigned_bbu_pool"].fillna("").astype(str)
    out["pool_count"] = int(pool_count)
    out["scenario"] = scenario_name
    if "service_status" not in out.columns:
        out["service_status"] = np.where(
            out["assigned_bbu_pool"].str.len() > 0,
            SERVED_STATUS,
            UNSERVED_DISTANCE,
        )
    if "assignment_stage" not in out.columns:
        out["assignment_stage"] = default_stage
    if "assignment_order" not in out.columns:
        out["assignment_order"] = 0
    if "reassigned_from_nearest" not in out.columns:
        if nearest_pool_map is not None:
            out["reassigned_from_nearest"] = (
                (out["service_status"] == SERVED_STATUS)
                & (
                    out["assigned_bbu_pool"]
                    != out["rrh_id"].map(nearest_pool_map).fillna("")
                )
            )
        else:
            out["reassigned_from_nearest"] = False

    out["changed_pool_vs_s2"] = (
        (out["service_status"] == SERVED_STATUS)
        & (out["assigned_bbu_pool"] != out["rrh_id"].map(s2_pool_map).fillna(""))
    )
    out = _attach_pool_area_metadata(out, pool_locations)
    _assert_distance_limits(out, f"{scenario_name} (K={pool_count})")
    return out[UNIFIED_ASSIGNMENT_COLS].copy()


def _solve_s3_fixed_traffic(
    balanced_raw,
    balanced_pools,
    scenario_sites,
    peak_load_map,
    pool_count,
    s2_pool_map,
    nearest_pool_map,
):
    records = build_area_constrained_records(
        balanced_raw,
        balanced_pools,
        scenario_sites,
    )
    traffic_result = assign_rrhs(records, peak_load_map, method="traffic")
    traffic_result, refinement_moves = refine_traffic_assignment(
        records,
        peak_load_map,
        traffic_result,
    )
    merged = traffic_result.merge(
        balanced_raw[[
            "rrh_id",
            "rrh_area_id",
            "rrh_area",
            "distance_limit_km",
        ]],
        on="rrh_id",
        how="inner",
        validate="one_to_one",
    ).rename(columns={
        "bbu_pool_id": "assigned_bbu_pool",
        "distance_km": "assigned_distance_km",
        "feasible_pool_count": "num_connectable_bbu_pools",
    })
    final_df = _finalize_assignment_schema(
        merged,
        pool_count=pool_count,
        scenario_name=TRAFFIC_BALANCED,
        pool_locations=balanced_pools,
        s2_pool_map=s2_pool_map,
        nearest_pool_map=nearest_pool_map,
        default_stage="traffic_fixed",
    )
    return final_df, int(refinement_moves)


def _solve_s4_relocated_traffic(
    scenario_sites,
    balanced_raw,
    balanced_pools,
    peak_load_map,
    peak_time,
    pool_count,
    s2_pool_map,
    nearest_pool_map,
    max_sweeps=TRAFFIC_MAX_SWEEPS,
):
    """Generalized alg_04 local-search BBU relocation for any fixed K."""
    if max_sweeps < 0:
        raise ValueError("traffic max_sweeps must be non-negative.")

    sites = scenario_sites.copy()
    sites["rrh_id"] = sites["rrh_id"].astype(str)
    area_by_rrh = balanced_raw.set_index("rrh_id")["rrh_area_id"]
    sites["area_id"] = sites["rrh_id"].map(area_by_rrh)
    if sites["area_id"].isna().any():
        raise ValueError("Some candidate sites lack an area assignment from S2.")
    sites["area_id"] = sites["area_id"].astype(int)
    if not sites["area_id"].isin(AREA_LIMITS_KM).all():
        raise ValueError("Candidate sites contain an unsupported area_id.")

    rrh_ids = sites["rrh_id"].tolist()
    rrh_loads = np.asarray([peak_load_map[rid] for rid in rrh_ids], dtype=float)
    distance_limits = np.asarray(
        [AREA_LIMITS_KM[int(aid)] for aid in sites["area_id"]],
        dtype=float,
    )

    layout_ord = _sort_pools(balanced_pools)
    pool_ids = layout_ord["bbu_pool"].astype(str).tolist()
    pool_areas = layout_ord["bbu_area_id"].to_numpy(dtype=int)

    candidate_sites = sites[["rrh_id", "area_id", "latitude", "longitude"]].copy()
    candidate_sites["easting_m"], candidate_sites["northing_m"] = (
        _project_coordinates(candidate_sites).T
    )
    candidate_sites = candidate_sites.sort_values("rrh_id").reset_index(drop=True)
    candidate_area_ids = candidate_sites["area_id"].to_numpy(dtype=int)
    site_ids = candidate_sites["rrh_id"].astype(str).to_numpy()

    rrh_coordinates = _project_coordinates(sites)
    site_coordinates = candidate_sites[["easting_m", "northing_m"]].to_numpy(dtype=float)
    distance_matrix = np.hypot(
        rrh_coordinates[:, np.newaxis, 0] - site_coordinates[np.newaxis, :, 0],
        rrh_coordinates[:, np.newaxis, 1] - site_coordinates[np.newaxis, :, 1],
    ) / 1000.0

    initial_positions = _position_ids(layout_ord, candidate_sites)
    if len(set(initial_positions.tolist())) != pool_count:
        raise ValueError("Initial BBU positions for S4 must be unique.")
    if not np.array_equal(candidate_area_ids[initial_positions], pool_areas):
        raise ValueError("Initial S4 positions must preserve S2 area quotas.")

    greedy_state = _greedy_assignment(
        initial_positions,
        distance_matrix,
        distance_limits,
        rrh_loads,
        rrh_ids,
        pool_ids,
    )
    if greedy_state is None:
        raise ValueError("Initial S2 positions leave an RRH without a feasible BBU.")

    current_positions = initial_positions.copy()
    last_moved_sweep = np.zeros(pool_count, dtype=int)
    init_cv, init_dist = _score_assignment(greedy_state)
    history_rows = [{
        "pool_count": pool_count,
        "sweep": 0,
        "move": 0,
        "bbu_pool": "",
        "bbu_area_id": pd.NA,
        "from_rrh_site_id": "",
        "to_rrh_site_id": "",
        "move_distance_km": 0.0,
        "traffic_cv_pct": init_cv,
        "mean_assigned_distance_km": init_dist,
    }]

    move_number = 0
    search_converged = False
    for sweep in range(1, max_sweeps + 1):
        changed_in_sweep = False
        sweep_pool_order = np.argsort(greedy_state["pool_loads_mbph"])[::-1]
        for pool_index in sweep_pool_order:
            orig_pos = int(current_positions[pool_index])
            best_position = orig_pos
            best_state = greedy_state
            best_score = _score_assignment(best_state)
            occupied = set(current_positions.tolist())
            area_candidates = np.flatnonzero(
                candidate_area_ids == pool_areas[pool_index]
            )
            for candidate_index in area_candidates:
                candidate_index = int(candidate_index)
                if candidate_index == orig_pos or candidate_index in occupied:
                    continue
                trial_positions = current_positions.copy()
                trial_positions[pool_index] = candidate_index
                trial_state = _greedy_assignment(
                    trial_positions,
                    distance_matrix,
                    distance_limits,
                    rrh_loads,
                    rrh_ids,
                    pool_ids,
                )
                if trial_state is None:
                    continue
                trial_score = _score_assignment(trial_state)
                is_better = trial_score[0] < best_score[0] - IMPROVEMENT_TOLERANCE
                is_equal_but_closer = (
                    abs(trial_score[0] - best_score[0]) <= IMPROVEMENT_TOLERANCE
                    and trial_score[1] < best_score[1] - 1e-6
                )
                if is_better or is_equal_but_closer:
                    best_position = candidate_index
                    best_state = trial_state
                    best_score = trial_score

            if best_position != orig_pos:
                move_km = float(
                    np.hypot(
                        site_coordinates[best_position, 0] - site_coordinates[orig_pos, 0],
                        site_coordinates[best_position, 1] - site_coordinates[orig_pos, 1],
                    )
                    / 1000.0
                )
                current_positions[pool_index] = best_position
                greedy_state = best_state
                last_moved_sweep[pool_index] = sweep
                move_number += 1
                changed_in_sweep = True
                history_rows.append({
                    "pool_count": pool_count,
                    "sweep": sweep,
                    "move": move_number,
                    "bbu_pool": pool_ids[pool_index],
                    "bbu_area_id": int(pool_areas[pool_index]),
                    "from_rrh_site_id": str(site_ids[orig_pos]),
                    "to_rrh_site_id": str(site_ids[best_position]),
                    "move_distance_km": move_km,
                    "traffic_cv_pct": best_score[0],
                    "mean_assigned_distance_km": best_score[1],
                })
        if not changed_in_sweep:
            search_converged = True
            break

    optimized_assignment, _, refinement_moves = _refined_assignment(
        current_positions,
        distance_matrix,
        distance_limits,
        rrh_ids,
        pool_ids,
        peak_load_map,
    )
    relocated_df = optimized_assignment.rename(columns={
        "bbu_pool_id": "assigned_bbu_pool",
        "distance_km": "assigned_distance_km",
        "feasible_pool_count": "num_connectable_bbu_pools",
    }).merge(
        balanced_raw[[
            "rrh_id",
            "rrh_area_id",
            "rrh_area",
            "distance_limit_km",
        ]],
        on="rrh_id",
        how="inner",
        validate="one_to_one",
    )

    init_xy = layout_ord[["easting_m", "northing_m"]].to_numpy(dtype=float)
    new_xy = site_coordinates[current_positions]
    relocated_layout = pd.DataFrame({
        "pool_count": pool_count,
        "bbu_pool": pool_ids,
        "bbu_area_id": pool_areas,
        "bbu_area": layout_ord["bbu_area"].to_numpy()
        if "bbu_area" in layout_ord.columns
        else "",
        "initial_rrh_site_id": site_ids[initial_positions],
        "initial_easting_m": init_xy[:, 0],
        "initial_northing_m": init_xy[:, 1],
        "rrh_site_id": site_ids[current_positions],
        "latitude": candidate_sites["latitude"].to_numpy()[current_positions],
        "longitude": candidate_sites["longitude"].to_numpy()[current_positions],
        "easting_m": new_xy[:, 0],
        "northing_m": new_xy[:, 1],
        "movement_from_fixed_km": np.linalg.norm(new_xy - init_xy, axis=1) / 1000.0,
        "moved": current_positions != initial_positions,
        "last_moved_sweep": last_moved_sweep,
        "peak_time": peak_time,
    })

    final_df = _finalize_assignment_schema(
        relocated_df,
        pool_count=pool_count,
        scenario_name=TRAFFIC_RELOCATED,
        pool_locations=relocated_layout,
        s2_pool_map=s2_pool_map,
        nearest_pool_map=nearest_pool_map,
        default_stage="traffic_relocated",
    )
    meta = {
        "search_moves": int(move_number),
        "search_converged": bool(search_converged),
        "refinement_moves": int(refinement_moves),
    }
    return final_df, relocated_layout, pd.DataFrame(history_rows), meta


def _solve_s5_fixed_mg(
    scenario_sites,
    balanced_raw,
    balanced_pools,
    prof_by_rrh,
    cap_mb,
    pool_count,
    s2_pool_map,
    nearest_pool_map,
):
    merged_meta, pools_ordered, dist_mat, f_mask = build_area_feasible_table(
        scenario_sites,
        balanced_raw,
        balanced_pools,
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
    final_df = _finalize_assignment_schema(
        mg_assign,
        pool_count=pool_count,
        scenario_name=MG_BALANCED,
        pool_locations=pools_ordered,
        s2_pool_map=s2_pool_map,
        nearest_pool_map=nearest_pool_map,
        default_stage="mg_fixed",
    )
    return final_df, pools_ordered


def _solve_s6_relocated_mg(
    scenario_sites,
    balanced_raw,
    balanced_pools,
    profile_data,
    cap_mb,
    max_sweeps,
    pool_count,
    s2_pool_map,
    nearest_pool_map,
):
    opt_mg_assign, opt_mg_layout, history_df = relocate_pools_for_multiplexing_gain(
        scenario_sites,
        balanced_raw,
        balanced_pools,
        profile_data,
        max_pool_capacity_mb=cap_mb,
        max_sweeps=max_sweeps,
    )
    final_df = _finalize_assignment_schema(
        opt_mg_assign,
        pool_count=pool_count,
        scenario_name=RELOCATED_FOR_MG,
        pool_locations=opt_mg_layout,
        s2_pool_map=s2_pool_map,
        nearest_pool_map=nearest_pool_map,
        default_stage="mg_relocated",
    )
    return final_df, opt_mg_layout, history_df


def _traffic_cv_by_slot(pool_profiles_df, pool_count, strategy):
    values = pool_profiles_df[list(TRAFFIC_COLUMNS)].to_numpy(dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    cv = np.divide(std, mean, out=np.zeros_like(std), where=mean > 0) * 100.0
    return pd.DataFrame({
        "pool_count": int(pool_count),
        "scenario": strategy,
        "sample_index": np.arange(SAMPLES_PER_DAY),
        "time": TIME_LABELS,
        "network_traffic_mb": values.sum(axis=0),
        "mean_bbu_traffic_mb": mean,
        "std_bbu_traffic_mb": std,
        "traffic_cv_pct": cv,
        "min_bbu_traffic_mb": values.min(axis=0),
        "max_bbu_traffic_mb": values.max(axis=0),
    })


def _enrich_summary(
    summary,
    assign_df,
    pool_metrics,
    layout_origin,
    cap_mb,
    relocated_layout=None,
    extra_meta=None,
):
    served = assign_df.loc[assign_df["service_status"] == SERVED_STATUS]
    dists = served["assigned_distance_km"].to_numpy(dtype=float)
    counts = pool_metrics["rrh_count"].to_numpy(dtype=int)

    at_global_peak = pool_metrics["traffic_at_global_peak_gb_per_10min"].to_numpy(dtype=float)
    mean_at_peak = float(at_global_peak.mean())
    max_at_peak = float(at_global_peak.max())

    pool_peaks_gb = pool_metrics["pool_peak_gb_per_10min"].to_numpy(dtype=float)
    mean_pool_peak = float(summary["mean_pool_peak_gb_per_10min"])
    max_pool_peak = float(summary["max_pool_peak_gb_per_10min"])

    cap_gb = (cap_mb / 1000.0) if cap_mb is not None else math.nan
    pools_over_cap = (
        int((pool_peaks_gb > cap_gb + 1e-9).sum()) if cap_mb is not None else 0
    )
    max_util_pct = (
        float(max_pool_peak / cap_gb * 100.0) if cap_mb is not None else math.nan
    )

    if relocated_layout is not None:
        moved_mask = relocated_layout["moved"].to_numpy(dtype=bool)
        moved_count = int(moved_mask.sum())
        moved_dists = relocated_layout.loc[moved_mask, "movement_from_fixed_km"]
        mean_all_move = float(relocated_layout["movement_from_fixed_km"].mean())
        mean_moved_move = float(moved_dists.mean()) if moved_count else 0.0
        max_move = float(moved_dists.max()) if moved_count else 0.0
    else:
        moved_count = 0
        mean_all_move = 0.0
        mean_moved_move = 0.0
        max_move = 0.0

    k = int(summary["pool_count"])
    enriched = dict(summary)
    enriched.update({
        "short_label": STRATEGY_STYLES[summary["scenario"]]["short"],
        "layout_origin": layout_origin,
        "median_distance_km": float(np.median(dists)) if len(dists) else math.nan,
        "p95_distance_km": float(np.quantile(dists, 0.95)) if len(dists) else math.nan,
        "min_rrhs_per_pool": int(counts.min()),
        "max_rrhs_per_pool": int(counts.max()),
        "rrh_count_range": int(counts.max() - counts.min()),
        "mean_pool_traffic_at_global_peak_gb_per_10min": mean_at_peak,
        "max_pool_traffic_at_global_peak_gb_per_10min": max_at_peak,
        "max_to_mean_global_peak_ratio": (
            max_at_peak / mean_at_peak if mean_at_peak > 0 else math.nan
        ),
        "max_to_mean_pool_peak_ratio": (
            max_pool_peak / mean_pool_peak if mean_pool_peak > 0 else math.nan
        ),
        "reassigned_from_nearest": int(assign_df["reassigned_from_nearest"].sum()),
        "rrhs_reassigned_vs_s2": int(assign_df["changed_pool_vs_s2"].sum()),
        "moved_pools": moved_count,
        "moved_pools_pct": moved_count / k * 100.0,
        "mean_pool_movement_km": mean_all_move,
        "mean_moved_pool_movement_km": mean_moved_move,
        "max_pool_movement_km": max_move,
        "max_pool_capacity_gb_per_10min": cap_gb,
        "pools_over_capacity": pools_over_cap,
        "max_pool_utilization_pct": max_util_pct,
        "search_moves": extra_meta.get("search_moves", 0) if extra_meta else 0,
        "refinement_moves": extra_meta.get("refinement_moves", 0) if extra_meta else 0,
    })
    return enriched


def _verify_conservation(assign_df, pool_profiles_df, prof_by_rrh, scenario_name, k):
    served_ids = assign_df.loc[
        assign_df["service_status"] == SERVED_STATUS, "rrh_id"
    ].astype(str).tolist()
    expected = (
        prof_by_rrh.loc[served_ids, list(TRAFFIC_COLUMNS)].sum(axis=0).to_numpy(dtype=float)
    )
    observed = pool_profiles_df[list(TRAFFIC_COLUMNS)].sum(axis=0).to_numpy(dtype=float)
    if not np.allclose(observed, expected, rtol=1e-10, atol=1e-6):
        raise ValueError(
            f"K={k}, {scenario_name} does not conserve served weekday traffic."
        )


def _save_fig(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return path


def _plot_tradeoffs(summary_df, pool_count, peak_time, output_path):
    figure, axes = plt.subplots(1, 3, figsize=(19, 5.8), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")

    panels = (
        ("global_multiplexing_gain", "Global Multiplexing Gain ($G_{mux}$)", "Distance vs. Multiplexing Gain"),
        ("peak_traffic_cv_pct", "Traffic load CV at global peak (%)", "Distance vs. Peak Traffic Balance"),
        ("std_rrhs_per_pool", "RRH-count std. dev. per pool", "Distance vs. RRH-count Balance"),
    )
    for ax, (ycol, ylabel, title) in zip(axes, panels):
        for row in summary_df.itertuples(index=False):
            style = STRATEGY_STYLES[row.scenario]
            size = 190 if style["marker"] == "*" else 105
            ax.scatter(
                row.mean_distance_km,
                getattr(row, ycol),
                s=size,
                marker=style["marker"],
                color=style["color"],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
            ax.annotate(
                style["short"],
                (row.mean_distance_km, getattr(row, ycol)),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=7.5,
                color="#222222",
            )
        ax.set_xlabel("Mean assigned RRH-to-BBU distance (km)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        if ycol == "global_multiplexing_gain":
            ax.set_ylim(bottom=1.0)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    figure.suptitle(
        f"BBU pool assignment algorithms trade-offs, K={pool_count}, global peak {peak_time}",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    return _save_fig(figure, output_path)


def _plot_summary_bars(summary_df, pool_count, peak_time, output_path):
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    x = np.arange(len(summary_df))
    labels = [STRATEGY_STYLES[s]["short"] for s in summary_df["scenario"]]
    colors = [STRATEGY_STYLES[s]["color"] for s in summary_df["scenario"]]

    specs = (
        (axes[0, 0], "global_multiplexing_gain", "$G_{mux}$ (higher better)", "Global Multiplexing Gain", 1.0),
        (axes[0, 1], "peak_traffic_cv_pct", "CV (%) (lower better)", f"Peak Traffic CV ({peak_time})", None),
        (axes[1, 0], "std_rrhs_per_pool", "Std. dev. (RRHs/pool)", "RRH-count Balance", None),
        (axes[1, 1], "mean_distance_km", "Mean distance (km)", "Mean Assigned Distance", None),
    )
    for ax, col, ylabel, title, hline in specs:
        vals = summary_df[col].to_numpy(dtype=float)
        bars = ax.bar(x, vals, color=colors, alpha=0.88, edgecolor="white", linewidth=0.6)
        if hline is not None:
            ax.axhline(hline, color="#333333", linestyle=":", linewidth=1.0)
        for bar, val in zip(bars, vals):
            if math.isfinite(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val,
                    f"{val:.3f}" if col == "global_multiplexing_gain" else f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
        ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        if col == "global_multiplexing_gain":
            ax.set_ylim(bottom=1.0)
        ax.grid(axis="y", alpha=0.24)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    figure.suptitle(
        f"Summary metrics across all assigment algorithms, K={pool_count}, peak {peak_time}",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    return _save_fig(figure, output_path)


def _plot_per_pool_comparison(pool_metrics_df, pool_count, peak_time, output_path):
    pool_ids = sorted(pool_metrics_df["assigned_bbu_pool"].unique(), key=_pool_sort_key)
    positions = np.arange(len(pool_ids))
    n_strat = len(STRATEGY_ORDER)
    width = 0.84 / n_strat

    figure, axes = plt.subplots(
        3, 1, figsize=(max(19, pool_count * 0.62), 12.5), sharex=True, constrained_layout=True
    )
    figure.patch.set_facecolor("#fbfbf8")

    for idx, strategy in enumerate(STRATEGY_ORDER):
        style = STRATEGY_STYLES[strategy]
        sub = (
            pool_metrics_df.loc[pool_metrics_df["scenario"] == strategy]
            .set_index("assigned_bbu_pool")
            .reindex(pool_ids)
        )
        offset = (idx - (n_strat - 1) / 2.0) * width
        axes[0].bar(
            positions + offset,
            sub["traffic_at_global_peak_gb_per_10min"].fillna(0.0),
            width,
            color=style["color"],
            label=style["short"],
            alpha=0.9,
        )
        axes[1].bar(
            positions + offset,
            sub["multiplexing_gain"].fillna(0.0),
            width,
            color=style["color"],
            alpha=0.9,
        )
        axes[2].bar(
            positions + offset,
            sub["rrh_count"].fillna(0.0),
            width,
            color=style["color"],
            alpha=0.9,
        )

    s1_rows = pool_metrics_df.loc[pool_metrics_df["scenario"] == DISTANCE_ONLY]
    axes[0].axhline(
        float(s1_rows["traffic_at_global_peak_gb_per_10min"].mean()),
        color="#333333", linestyle="--", linewidth=1.0, label="Network mean",
    )
    axes[1].axhline(1.0, color="#333333", linestyle=":", linewidth=1.0)
    axes[2].axhline(
        float(s1_rows["rrh_count"].mean()),
        color="#333333", linestyle="--", linewidth=1.0,
    )

    axes[0].set_ylabel("Traffic at peak\n(GB / 10 min)")
    axes[0].set_title(f"Traffic per pool at global peak ({peak_time})", loc="left", fontweight="bold")
    axes[1].set_ylabel("Per-pool $G_{mux,p}$")
    axes[1].set_title("Multiplexing Gain per pool", loc="left", fontweight="bold")
    axes[2].set_ylabel("Assigned RRHs")
    axes[2].set_title("RRH count per pool", loc="left", fontweight="bold")
    axes[2].set_xlabel("BBU pool ID")
    axes[2].set_xticks(positions, pool_ids, rotation=90, fontsize=7.5)
    axes[0].legend(ncol=4, fontsize=8, frameon=False, loc="upper right")

    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    figure.suptitle(
        f"Per-pool comparison, K={pool_count}, peak {peak_time}",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    return _save_fig(figure, output_path)


def _plot_traffic_cv_by_10min(time_df, peak_index, pool_count, output_path):
    figure, axis = plt.subplots(figsize=(14, 6), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    peak_hour = peak_index / SAMPLES_PER_HOUR

    for strategy in STRATEGY_ORDER:
        style = STRATEGY_STYLES[strategy]
        sub = time_df.loc[time_df["scenario"] == strategy].sort_values("sample_index")
        axis.plot(
            sub["sample_index"] / SAMPLES_PER_HOUR,
            sub["traffic_cv_pct"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            label=style["short"],
        )

    axis.axvline(peak_hour, color="#c44536", linestyle=":", linewidth=1.4, label=f"Peak {TIME_LABELS[peak_index]}")
    ticks = np.arange(0, SAMPLES_PER_DAY, 12)
    axis.set_xticks(ticks / SAMPLES_PER_HOUR, [TIME_LABELS[i] for i in ticks], rotation=45)
    axis.set_xlabel("Time of day (10-minute samples)")
    axis.set_ylabel("Traffic load CV across pools (%)")
    axis.set_title(
        f"Weekday traffic balance across pools by 10-min slot, K={pool_count}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(alpha=0.24)
    axis.legend(ncol=3, fontsize=8.5, frameon=True, facecolor="white")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    return _save_fig(figure, output_path)


def _plot_distance_cdf(assignments_df, summary_df, pool_count, peak_time, output_path):
    figure, axis = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")

    for strategy in STRATEGY_ORDER:
        style = STRATEGY_STYLES[strategy]
        served = assignments_df.loc[
            (assignments_df["scenario"] == strategy)
            & (assignments_df["service_status"] == SERVED_STATUS)
        ]
        distances = np.sort(served["assigned_distance_km"].to_numpy(dtype=float))
        cumulative = np.arange(1, len(distances) + 1) / max(1, len(distances))
        row = summary_df.loc[summary_df["scenario"] == strategy].iloc[0]
        axis.step(
            distances,
            cumulative,
            where="post",
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            label=(
                f"{style['short']} (mean {row['mean_distance_km']:.2f} km, "
                f"P95 {row['p95_distance_km']:.2f} km)"
            ),
        )

    axis.set_xlabel("Assigned RRH-to-BBU distance (km)")
    axis.set_ylabel("Fraction of served RRHs")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0, 1.02)
    axis.set_xlim(left=0)
    axis.grid(alpha=0.24)
    axis.legend(frameon=False, fontsize=8.5, loc="lower right")
    axis.set_title(
        f"Assigned distance CDF, K={pool_count}, peak {peak_time}",
        loc="left",
        fontweight="bold",
    )
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    return _save_fig(figure, output_path)


def _plot_relocation_comparison_map(
    scenario_sites,
    s4_layout,
    s6_layout,
    boundary_file,
    pool_count,
    output_path,
):
    figure, axis = plt.subplots(figsize=(13.5, 10.5), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.set_facecolor("#fbfbf8")

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:25831", always_xy=True)
    legend_handles = []

    for area_idx, group in enumerate(_read_kml_boundary_groups(boundary_file)):
        color = AREA_COLORS[area_idx % len(AREA_COLORS)]
        for ring in group["outer"]:
            ex, ny = transformer.transform(ring[:, 0], ring[:, 1])
            axis.plot(np.asarray(ex) / 1000.0, np.asarray(ny) / 1000.0, color=color, linewidth=1.3, zorder=0)
        for hole in group["holes"]:
            ex, ny = transformer.transform(hole[:, 0], hole[:, 1])
            axis.plot(np.asarray(ex) / 1000.0, np.asarray(ny) / 1000.0, color=color, linewidth=0.9, linestyle=":", zorder=0)
        legend_handles.append(Line2D([0], [0], color=color, linewidth=1.4, label=f"Area: {group['name']}"))

    rrh_ex, rrh_ny = transformer.transform(
        scenario_sites["longitude"].to_numpy(dtype=float),
        scenario_sites["latitude"].to_numpy(dtype=float),
    )
    axis.scatter(np.asarray(rrh_ex) / 1000.0, np.asarray(rrh_ny) / 1000.0, color="#94a3b8", s=9, alpha=0.5, zorder=1)
    axis.scatter(
        s4_layout["initial_easting_m"] / 1000.0,
        s4_layout["initial_northing_m"] / 1000.0,
        marker="x", s=70, color="#334155", linewidth=1.5, zorder=3,
    )

    for label, layout, style in (
        ("PTB-2", s4_layout, STRATEGY_STYLES[TRAFFIC_RELOCATED]),
        ("MGB-2", s6_layout, STRATEGY_STYLES[RELOCATED_FOR_MG]),
    ):
        moved = layout.loc[layout["moved"]]
        if moved.empty:
            continue
        axis.scatter(
            moved["easting_m"] / 1000.0,
            moved["northing_m"] / 1000.0,
            marker=style["marker"],
            s=170 if style["marker"] == "*" else 95,
            facecolor=style["color"],
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )
        for row in moved.itertuples(index=False):
            axis.annotate(
                "",
                xy=(row.easting_m / 1000.0, row.northing_m / 1000.0),
                xytext=(row.initial_easting_m / 1000.0, row.initial_northing_m / 1000.0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "mutation_scale": 8,
                    "color": style["color"],
                    "linewidth": 1.2,
                    "alpha": 0.82,
                },
                zorder=4,
            )
        legend_handles.append(
            Line2D(
                [0], [0],
                marker=style["marker"],
                linestyle="none",
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markersize=10 if style["marker"] == "*" else 8,
                label=f"{label} (moved={len(moved)}/{pool_count})",
            )
        )

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#94a3b8", markersize=5, label="RRH sites"),
        Line2D([0], [0], marker="x", linestyle="none", markeredgecolor="#334155", markeredgewidth=1.5, markersize=8, label="Initial S2 pool sites"),
    ] + legend_handles

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Easting (km)")
    axis.set_ylabel("Northing (km)")
    axis.set_title(
        f"RCB initial vs PTB-2 (traffic) and MGB-2 (MG) relocated BBU pools, K={pool_count}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(alpha=0.22, linestyle="--")
    axis.legend(handles=legend_handles, loc="best", frameon=True, facecolor="white", fontsize=8.5)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.set_xlim(395, 440)
    axis.set_xticks(np.arange(395, 441, 5))
    return _save_fig(figure, output_path)


def run_unified_fixed_k(
    k_pool=DEFAULT_K_POOL,
    max_pool_capacity=None,
    capacity_unit="gb_per_10min",
    traffic_max_sweeps=TRAFFIC_MAX_SWEEPS,
    mg_max_sweeps=3,
    scenario_file=DEFAULT_SCENARIO_FILE,
    schedule_file=DEFAULT_SCHEDULE_FILE,
    profile_file=DEFAULT_PROFILE_FILE,
    boundary_file=DEFAULT_BOUNDARY_FILE,
    fixed_assignments_dir=DEFAULT_FIXED_ASSIGNMENTS_DIR,
    result_dir=DEFAULT_RESULT_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    k = int(k_pool)
    if k <= 0:
        raise ValueError(f"k_pool must be positive; received {k}.")
    cap_mb = capacity_to_mb_per_10min(max_pool_capacity, unit=capacity_unit)

    result_root = Path(result_dir)
    output_root = Path(output_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    scenario_sites = pd.read_csv(scenario_file, dtype={"rrh_id": str})
    expected_rrhs = set(scenario_sites["rrh_id"].astype(str))
    nearest_raw, nearest_pools, balanced_raw, balanced_pools = _load_cmp02_baselines(
        fixed_assignments_dir, k, expected_rrhs
    )

    profile_data = load_or_build_weekday_profiles(
        scenario_sites,
        scenario_file=scenario_file,
        profile_file=profile_file,
        schedule_file=schedule_file,
        raw_load_file=result_root / "rrh_traffic_load_current_scenario.csv",
    )
    profile_data["rrh_id"] = profile_data["rrh_id"].astype(str)
    prof_by_rrh = profile_data.set_index("rrh_id")

    global_profile = build_global_10min_profile(profile_data)
    peak_index, network_peak_mb = find_global_peak(global_profile)
    peak_time = TIME_LABELS[peak_index]
    peak_col = TRAFFIC_COLUMNS[peak_index]
    peak_load_map = (prof_by_rrh[peak_col].astype(float) * SAMPLES_PER_HOUR).to_dict()

    s2_pool_map = dict(
        zip(balanced_raw["rrh_id"].astype(str), balanced_raw["assigned_bbu_pool"].astype(str))
    )
    nearest_pool_map = dict(
        zip(balanced_raw["rrh_id"].astype(str), balanced_raw["nearest_bbu_pool"].astype(str))
    )

    # S1: Distance-only nearest pool (cmp_02)
    s1_assign = _finalize_assignment_schema(
        nearest_raw,
        pool_count=k,
        scenario_name=DISTANCE_ONLY,
        pool_locations=nearest_pools,
        s2_pool_map=s2_pool_map,
        nearest_pool_map=dict(
            zip(nearest_raw["rrh_id"].astype(str), nearest_raw["nearest_bbu_pool"].astype(str))
        ),
        default_stage="nearest_pool",
    )
    # S2: RRH-count balanced (cmp_02)
    s2_assign = _finalize_assignment_schema(
        balanced_raw,
        pool_count=k,
        scenario_name=RRH_COUNT_BALANCED,
        pool_locations=balanced_pools,
        s2_pool_map=s2_pool_map,
        nearest_pool_map=nearest_pool_map,
        default_stage="rrh_count_balanced",
    )
    # S3: Fixed peak-traffic balanced (alg_03 + alg_02 on S2 layout)
    s3_assign, s3_ref_moves = _solve_s3_fixed_traffic(
        balanced_raw,
        balanced_pools,
        scenario_sites,
        peak_load_map,
        k,
        s2_pool_map,
        nearest_pool_map,
    )
    # S4: Relocated peak-traffic balanced (alg_04 helpers starting from S2 layout)
    s4_assign, s4_layout, s4_history, s4_meta = _solve_s4_relocated_traffic(
        scenario_sites,
        balanced_raw,
        balanced_pools,
        peak_load_map,
        peak_time,
        k,
        s2_pool_map,
        nearest_pool_map,
        max_sweeps=traffic_max_sweeps,
    )
    # S5: Fixed MG balanced (alg_05 on S2 layout)
    s5_assign, s5_pools = _solve_s5_fixed_mg(
        scenario_sites,
        balanced_raw,
        balanced_pools,
        prof_by_rrh,
        cap_mb,
        k,
        s2_pool_map,
        nearest_pool_map,
    )
    # S6: Relocated MG balanced (alg_05 starting from S2 layout)
    s6_assign, s6_layout, s6_history = _solve_s6_relocated_mg(
        scenario_sites,
        balanced_raw,
        balanced_pools,
        profile_data,
        cap_mb,
        mg_max_sweeps,
        k,
        s2_pool_map,
        nearest_pool_map,
    )

    strategy_bundles = (
        (DISTANCE_ONLY, s1_assign, nearest_pools, "cmp_02 distance-only", None, None),
        (RRH_COUNT_BALANCED, s2_assign, balanced_pools, "cmp_02 RRH-count balanced", None, None),
        (TRAFFIC_BALANCED, s3_assign, balanced_pools, "S2 fixed layout", None, {"refinement_moves": s3_ref_moves}),
        (TRAFFIC_RELOCATED, s4_assign, s4_layout, "S2 layout (traffic-relocated)", s4_layout, s4_meta),
        (MG_BALANCED, s5_assign, s5_pools, "S2 fixed layout", None, None),
        (RELOCATED_FOR_MG, s6_assign, s6_layout, "S2 layout (MG-relocated)", s6_layout, None),
    )

    summaries = []
    all_assignments = []
    all_pool_metrics = []
    all_pool_profiles = []
    all_time_cv = []

    for strategy, assign_df, pool_locs, layout_origin, reloc_layout, extra_meta in strategy_bundles:
        summary, p_metrics, p_profs = evaluate_assignment_mg(
            assign_df, profile_data, pool_locs, peak_index, k, strategy
        )
        _verify_conservation(assign_df, p_profs, prof_by_rrh, strategy, k)
        summaries.append(
            _enrich_summary(
                summary,
                assign_df,
                p_metrics,
                layout_origin=layout_origin,
                cap_mb=cap_mb,
                relocated_layout=reloc_layout,
                extra_meta=extra_meta,
            )
        )
        all_assignments.append(assign_df)
        all_pool_metrics.append(p_metrics)
        all_pool_profiles.append(p_profs)
        all_time_cv.append(_traffic_cv_by_slot(p_profs, k, strategy))

    summary_df = pd.DataFrame(summaries)
    assignments_df = pd.concat(all_assignments, ignore_index=True)
    pool_metrics_df = pd.concat(all_pool_metrics, ignore_index=True)
    pool_profiles_df = pd.concat(all_pool_profiles, ignore_index=True)
    time_cv_df = pd.concat(all_time_cv, ignore_index=True)

    summary_path = result_root / f"unified_summary_k{k}.csv"
    assignments_path = result_root / f"unified_rrh_assignments_k{k}.csv"
    pool_metrics_path = result_root / f"unified_pool_metrics_k{k}.csv"
    pool_profiles_path = result_root / f"unified_pool_traffic_10min_k{k}.csv"
    time_cv_path = result_root / f"unified_traffic_cv_by_10min_k{k}.csv"
    s4_loc_path = result_root / f"unified_relocated_locations_traffic_k{k}.csv"
    s4_hist_path = result_root / f"unified_relocated_history_traffic_k{k}.csv"
    s6_loc_path = result_root / f"unified_relocated_locations_mg_k{k}.csv"
    s6_hist_path = result_root / f"unified_relocated_history_mg_k{k}.csv"

    summary_df.to_csv(summary_path, index=False)
    assignments_df.to_csv(assignments_path, index=False)
    pool_metrics_df.to_csv(pool_metrics_path, index=False)
    pool_profiles_df.to_csv(pool_profiles_path, index=False)
    time_cv_df.to_csv(time_cv_path, index=False)
    s4_layout.to_csv(s4_loc_path, index=False)
    s4_history.to_csv(s4_hist_path, index=False)
    s6_layout.to_csv(s6_loc_path, index=False)
    s6_history.to_csv(s6_hist_path, index=False)

    figures = [
        _plot_tradeoffs(summary_df, k, peak_time, output_root / f"unified_tradeoffs_k{k}.png"),
        _plot_summary_bars(summary_df, k, peak_time, output_root / f"unified_summary_bars_k{k}.png"),
        _plot_per_pool_comparison(pool_metrics_df, k, peak_time, output_root / f"unified_per_pool_comparison_k{k}.png"),
        _plot_traffic_cv_by_10min(time_cv_df, peak_index, k, output_root / f"unified_traffic_cv_by_10min_k{k}.png"),
        _plot_distance_cdf(assignments_df, summary_df, k, peak_time, output_root / f"unified_distance_cdf_k{k}.png"),
        _plot_relocation_comparison_map(
            scenario_sites, s4_layout, s6_layout, boundary_file, k,
            output_root / f"unified_relocation_comparison_map_k{k}.png",
        ),
    ]

    return {
        "k_pool": k,
        "peak_time": peak_time,
        "network_peak_tb_per_10min": network_peak_mb / 1_000_000.0,
        "summary": summary_df,
        "assignments": assignments_df,
        "pool_metrics": pool_metrics_df,
        "time_cv": time_cv_df,
        "s4_meta": s4_meta,
        "result_paths": [
            summary_path, assignments_path, pool_metrics_path,
            pool_profiles_path, time_cv_path, s4_loc_path,
            s4_hist_path, s6_loc_path, s6_hist_path,
        ],
        "figures": figures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-pool", type=int, default=DEFAULT_K_POOL)
    parser.add_argument("--max-pool-capacity", type=float, default=None)
    parser.add_argument("--capacity-unit", choices=CAPACITY_UNITS, default="gb_per_10min")
    parser.add_argument("--traffic-max-sweeps", type=int, default=TRAFFIC_MAX_SWEEPS)
    parser.add_argument("--mg-max-sweeps", type=int, default=3)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO_FILE)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE_FILE)
    parser.add_argument("--profile-file", type=Path, default=DEFAULT_PROFILE_FILE)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY_FILE)
    parser.add_argument("--fixed-assignments-dir", type=Path, default=DEFAULT_FIXED_ASSIGNMENTS_DIR)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    res = run_unified_fixed_k(
        k_pool=args.k_pool,
        max_pool_capacity=args.max_pool_capacity,
        capacity_unit=args.capacity_unit,
        traffic_max_sweeps=args.traffic_max_sweeps,
        mg_max_sweeps=args.mg_max_sweeps,
        scenario_file=args.scenario,
        schedule_file=args.schedule,
        profile_file=args.profile_file,
        boundary_file=args.boundary,
        fixed_assignments_dir=args.fixed_assignments_dir,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
    )

    cap_label = (
        "infinite"
        if args.max_pool_capacity is None
        else f"{args.max_pool_capacity:g} {args.capacity_unit}"
    )
    print(
        f"Unified 6-strategy run complete · K={res['k_pool']} · "
        f"global peak {res['peak_time']} ({res['network_peak_tb_per_10min']:.3f} TB/10 min) · "
        f"capacity={cap_label}"
    )
    print(
        f"S4 traffic relocation: moves={res['s4_meta']['search_moves']}, "
        f"converged={res['s4_meta']['search_converged']}, "
        f"refinement_moves={res['s4_meta']['refinement_moves']}"
    )
    cols = [
        "short_label",
        "served_rrhs",
        "unserved_capacity_rrhs",
        "global_multiplexing_gain",
        "capacity_reduction_pct",
        "peak_traffic_cv_pct",
        "mean_daily_traffic_cv_pct",
        "std_rrhs_per_pool",
        "mean_distance_km",
        "p95_distance_km",
        "moved_pools",
        "pools_over_capacity",
    ]
    print(res["summary"][cols].round(4).to_string(index=False))
    print("\nSaved CSVs:")
    for path in res["result_paths"]:
        print(f"  {path.resolve()}")
    print("\nSaved figures:")
    for path in res["figures"]:
        print(f"  {path.resolve()}")


if __name__ == "__main__":
    main()