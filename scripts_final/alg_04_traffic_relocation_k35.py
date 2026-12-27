#!/usr/bin/env python3
"""Explore traffic-aware BBU relocation to existing RRH locations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer

if __package__:
    from .cmp_04_realistic_weekday_traffic_analysis import (
        TIME_LABELS,
        build_global_10min_profile,
        build_mean_weekday_traffic,
        find_global_peak,
    )
    from .alg_03_traffic_balancing_area_split import (
        AREA_LIMITS_KM,
        read_peak_traffic_rates,
    )
    from .alg_02_traffic_balancing_peak import (
        assign_rrhs,
        build_connection_records,
        refine_traffic_assignment,
    )
    from .util_generate_rrh_traffic_load import (
        DAYS,
        DEFAULT_SCENARIO_FILE,
        DEFAULT_SCHEDULE_FILE,
        SAMPLES_PER_DAY,
        generate_traffic_load,
    )
else:
    from cmp_04_realistic_weekday_traffic_analysis import (
        TIME_LABELS,
        build_global_10min_profile,
        build_mean_weekday_traffic,
        find_global_peak,
    )
    from alg_03_traffic_balancing_area_split import (
        AREA_LIMITS_KM,
        read_peak_traffic_rates,
    )
    from alg_02_traffic_balancing_peak import (
        assign_rrhs,
        build_connection_records,
        refine_traffic_assignment,
    )
    from util_generate_rrh_traffic_load import (
        DAYS,
        DEFAULT_SCENARIO_FILE,
        DEFAULT_SCHEDULE_FILE,
        SAMPLES_PER_DAY,
        generate_traffic_load,
    )


BASE_DIR = Path(__file__).resolve().parents[1]
POOL_COUNT = 35
DEFAULT_LAYOUT_FILE = (
    BASE_DIR
    / "scripts_final"
    / "results"
    / "area_load_balance_comparison"
    / "bbu_rrh_counts_rrh_count_balanced_k35.csv"
)
DEFAULT_AREA_ASSIGNMENTS_FILE = (
    BASE_DIR
    / "scripts_final"
    / "results"
    / "area_split_load_balancing"
    / "rrh_assignments_area_split_comparison.csv"
)
DEFAULT_RESULT_DIR = BASE_DIR / "scripts_final" / "results" / "bbu_relocation"
DEFAULT_OUTPUT_DIR = BASE_DIR / "scripts_final" / "outputs" / "bbu_relocation"
MAX_SWEEPS = 10
IMPROVEMENT_TOLERANCE = 1e-5
POOL_COLORS = ("#2878b5", "#e38b24", "#2a9d68")


def _project_coordinates(sites):
    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:25831",
        always_xy=True,
    )
    eastings, northings = transformer.transform(
        sites["longitude"].astype(float).to_list(),
        sites["latitude"].astype(float).to_list(),
    )
    return np.column_stack((eastings, northings))


def _position_ids(layout, candidates):
    candidate_ids = candidates["rrh_id"].astype(str).to_numpy()
    candidate_areas = candidates["area_id"].to_numpy(dtype=int)
    candidate_xy = candidates[["easting_m", "northing_m"]].to_numpy(dtype=float)
    layout_xy = layout[["easting_m", "northing_m"]].to_numpy(dtype=float)
    position_indices = []
    used = set()

    for row_index, pool in layout.iterrows():
        eligible = np.flatnonzero(candidate_areas == int(pool["bbu_area_id"]))
        distances = np.linalg.norm(candidate_xy[eligible] - layout_xy[row_index], axis=1)
        order = np.lexsort((candidate_ids[eligible], distances))
        selected = next(
            (int(eligible[index]) for index in order if int(eligible[index]) not in used),
            None,
        )
        if selected is None:
            raise ValueError(
                f"No unique existing RRH location remains for {pool['bbu_pool']}."
            )
        position_indices.append(selected)
        used.add(selected)
    return np.asarray(position_indices, dtype=int)


def _greedy_assignment(position_indices, distances_km, distance_limits_km,
                       loads, rrh_ids, pool_ids):
    selected_distances = distances_km[:, position_indices]
    feasible = selected_distances <= distance_limits_km[:, np.newaxis] + 1e-9
    feasible_counts = feasible.sum(axis=1)
    if (feasible_counts == 0).any():
        return None

    minimum_distances = np.where(
        feasible,
        selected_distances,
        np.inf,
    ).min(axis=1)
    assigned = np.full(len(rrh_ids), -1, dtype=int)
    pool_loads = np.zeros(len(pool_ids), dtype=float)
    fixed_indices = sorted(
        np.flatnonzero(feasible_counts == 1),
        key=lambda index: rrh_ids[index],
    )
    for rrh_index in fixed_indices:
        pool_index = int(np.flatnonzero(feasible[rrh_index])[0])
        assigned[rrh_index] = pool_index
        pool_loads[pool_index] += loads[rrh_index]

    flexible_indices = sorted(
        np.flatnonzero(feasible_counts > 1),
        key=lambda index: (
            feasible_counts[index],
            -loads[index],
            minimum_distances[index],
            rrh_ids[index],
        ),
    )
    for rrh_index in flexible_indices:
        candidates = np.flatnonzero(feasible[rrh_index])
        pool_index = min(
            candidates,
            key=lambda index: (
                pool_loads[index],
                selected_distances[rrh_index, index],
                pool_ids[index],
            ),
        )
        assigned[rrh_index] = pool_index
        pool_loads[pool_index] += loads[rrh_index]

    return {
        "assigned": assigned,
        "pool_loads_mbph": pool_loads,
        "distances_km": selected_distances[
            np.arange(len(rrh_ids)),
            assigned,
        ],
        "feasible_counts": feasible_counts,
    }


def _score_assignment(result):
    loads = result["pool_loads_mbph"]
    mean_load = float(loads.mean())
    traffic_cv = float(loads.std(ddof=0) / mean_load * 100)
    mean_distance = float(result["distances_km"].mean())
    return traffic_cv, mean_distance


def _connection_records(position_indices, distance_matrix_km,
                        distance_limits_km, rrh_ids, pool_ids):
    distances = distance_matrix_km[:, position_indices]
    feasible = distances <= distance_limits_km[:, np.newaxis] + 1e-9
    rows = []
    for rrh_index, rrh_id in enumerate(rrh_ids):
        feasible_indices = np.flatnonzero(feasible[rrh_index])
        if not len(feasible_indices):
            raise ValueError(
                f"Relocated sites leave RRH {rrh_id!r} without a feasible BBU."
            )
        feasible_pools = [pool_ids[index] for index in feasible_indices]
        feasible_distances = distances[rrh_index, feasible_indices].tolist()
        rows.append({
            "rrh_id": rrh_id,
            "site_id": rrh_id,
            "bbu_pool": feasible_pools[0],
            "feasible_bbu_pools": feasible_pools,
            "feasible_distances_km": feasible_distances,
            "max_allowed_distance_km": float(distance_limits_km[rrh_index]),
        })
    return build_connection_records(pd.DataFrame(rows))


def _refined_assignment(position_indices, distance_matrix_km,
                        distance_limits_km, rrh_ids, pool_ids, load_map):
    records = _connection_records(
        position_indices,
        distance_matrix_km,
        distance_limits_km,
        rrh_ids,
        pool_ids,
    )
    assignment = assign_rrhs(records, load_map, method="traffic")
    assignment, move_count = refine_traffic_assignment(
        records,
        load_map,
        assignment,
    )
    return assignment, records, move_count


def _pool_metrics(assignment, pool_ids, loads_mbph):
    rows = assignment.copy()
    rows["traffic_load_mbph"] = rows["rrh_id"].map(loads_mbph)
    if rows["traffic_load_mbph"].isna().any():
        raise ValueError("An assigned RRH is missing its peak traffic load.")
    metrics = (
        rows.groupby("assigned_bbu_pool")
        .agg(
            rrh_count=("rrh_id", "size"),
            traffic_load_mbph=("traffic_load_mbph", "sum"),
            mean_distance_km=("assigned_distance_km", "mean"),
            max_distance_km=("assigned_distance_km", "max"),
        )
        .reindex(pool_ids, fill_value=0)
    )
    metrics.index.name = "bbu_pool"
    metrics["traffic_gb_per_10min"] = (
        metrics["traffic_load_mbph"] / 6000
    )
    return metrics.reset_index()


def _summary_row(case, metrics, peak_time, network_peak_mb):
    loads = metrics["traffic_gb_per_10min"].to_numpy(dtype=float)
    counts = metrics["rrh_count"].to_numpy(dtype=float)
    mean_load = float(loads.mean())
    peak_pool_index = int(np.argmax(loads))
    nonempty = counts > 0
    return {
        "case": case,
        "pool_count": len(metrics),
        "peak_time": peak_time,
        "network_peak_tb_per_10min": network_peak_mb / 1_000_000,
        "traffic_cv_pct": float(loads.std(ddof=0) / mean_load * 100),
        "mean_pool_load_gb_per_10min": mean_load,
        "max_pool_load_gb_per_10min": float(loads[peak_pool_index]),
        "max_pool_id": str(metrics.iloc[peak_pool_index]["bbu_pool"]),
        "max_to_mean_load_ratio": float(loads[peak_pool_index] / mean_load),
        "mean_rrhs_per_pool": float(counts.mean()),
        "std_rrhs_per_pool": float(counts.std(ddof=0)),
        "min_rrhs_per_pool": int(counts.min()),
        "max_rrhs_per_pool": int(counts.max()),
        "rrh_count_range": int(counts.max() - counts.min()),
        "mean_assigned_distance_km": float(
            np.average(
                metrics.loc[nonempty, "mean_distance_km"],
                weights=counts[nonempty],
            )
        ),
        "max_assigned_distance_km": float(metrics["max_distance_km"].max()),
    }


def _plot_pool_loads(comparison, peak_time, output):
    pool_ids = comparison["bbu_pool"].drop_duplicates().to_list()
    positions = np.arange(len(pool_ids))
    width = 0.38
    figure, axis = plt.subplots(figsize=(17, 7), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    for offset, (case, color) in enumerate(zip(
        ("Fixed positions", "Relocated positions"),
        POOL_COLORS[:2],
    )):
        selected = (
            comparison.loc[comparison["case"] == case]
            .set_index("bbu_pool")
            .reindex(pool_ids)
        )
        axis.bar(
            positions + (offset - 0.5) * width,
            selected["traffic_gb_per_10min"],
            width,
            label=case,
            color=color,
        )
    axis.set_xticks(positions, pool_ids, rotation=90, fontsize=8)
    axis.set_xlabel("BBU pool")
    axis.set_ylabel("Traffic at peak (GB per 10 minutes)")
    axis.set_title(
        f"Traffic by BBU pool before and after relocation · K={POOL_COUNT} · "
        f"{peak_time}",
        loc="left",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output


def _plot_locations(sites, original_layout, relocated_layout, output):
    figure, axis = plt.subplots(figsize=(10, 9), constrained_layout=True)
    figure.patch.set_facecolor("#fbfbf8")
    axis.scatter(
        sites["easting_m"] / 1000,
        sites["northing_m"] / 1000,
        s=5,
        color="#b9c0c8",
        alpha=0.6,
        label="Existing RRH sites",
        zorder=1,
    )
    for old, new in zip(original_layout.itertuples(), relocated_layout.itertuples()):
        axis.plot(
            [old.easting_m / 1000, new.easting_m / 1000],
            [old.northing_m / 1000, new.northing_m / 1000],
            color="#707070",
            linewidth=0.7,
            alpha=0.5,
            zorder=2,
        )
    axis.scatter(
        original_layout["easting_m"] / 1000,
        original_layout["northing_m"] / 1000,
        marker="x",
        s=45,
        color="#2878b5",
        label="Fixed BBU positions",
        zorder=3,
    )
    axis.scatter(
        relocated_layout["easting_m"] / 1000,
        relocated_layout["northing_m"] / 1000,
        marker="*",
        s=110,
        color="#d55e00",
        edgecolor="white",
        linewidth=0.5,
        label="Relocated BBU positions",
        zorder=4,
    )
    axis.set_xlabel("Easting (km, EPSG:25831)")
    axis.set_ylabel("Northing (km, EPSG:25831)")
    axis.set_title(
        "Fixed and traffic-aware relocated BBU positions",
        loc="left",
        fontweight="bold",
    )
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.2)
    axis.legend(frameon=True, facecolor="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output


def run_experiment(
    scenario_file=DEFAULT_SCENARIO_FILE,
    schedule_file=DEFAULT_SCHEDULE_FILE,
    layout_file=DEFAULT_LAYOUT_FILE,
    area_assignments_file=DEFAULT_AREA_ASSIGNMENTS_FILE,
    result_dir=DEFAULT_RESULT_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    result_root = Path(result_dir)
    output_root = Path(output_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    scenario = pd.read_csv(scenario_file, dtype={"rrh_id": str})
    layout = pd.read_csv(layout_file, dtype={"bbu_pool": str})
    layout = layout.loc[layout["pool_count"].eq(POOL_COUNT)].sort_values(
        "bbu_pool"
    ).reset_index(drop=True)
    area_assignments = pd.read_csv(
        area_assignments_file,
        dtype={"rrh_id": str, "assigned_bbu_pool": str},
    )
    area_assignments = area_assignments.loc[
        area_assignments["pool_count"].eq(POOL_COUNT)
        & area_assignments["scenario"].eq("Area split, traffic balanced")
    ].copy()
    if len(layout) != POOL_COUNT or len(area_assignments) != len(scenario):
        raise ValueError("K=35 inputs must include all pools and RRHs.")

    area_by_rrh = area_assignments.set_index("rrh_id")["rrh_area_id"]
    scenario["area_id"] = scenario["rrh_id"].map(area_by_rrh)
    if scenario["area_id"].isna().any():
        raise ValueError("Some candidate sites have no current area assignment.")
    scenario["area_id"] = scenario["area_id"].astype(int)
    if not scenario["area_id"].isin(AREA_LIMITS_KM).all():
        raise ValueError("Candidate sites contain an unknown area.")

    raw_load_path = result_root / "rrh_traffic_load_current_scenario.csv"
    generated_samples = generate_traffic_load(
        scenario_file=scenario_file,
        schedule_file=schedule_file,
        output_file=raw_load_path,
        assume_first_sample_at_midnight=True,
    )
    if generated_samples != len(scenario) * len(DAYS) * SAMPLES_PER_DAY:
        raise ValueError("Generated traffic sample count does not match the scenario.")
    loads = pd.read_csv(
        raw_load_path,
        dtype={"rrh_id": str, "day_of_week": str, "time": str},
    )
    scenario_metadata = scenario.copy()
    scenario_metadata["site_id"] = scenario_metadata["rrh_id"]
    mean_profiles = build_mean_weekday_traffic(loads, scenario_metadata)
    global_profile = build_global_10min_profile(mean_profiles)
    peak_index, network_peak_mb = find_global_peak(global_profile)
    peak_time = TIME_LABELS[peak_index]
    rrh_ids = scenario["rrh_id"].astype(str).to_list()
    load_map = read_peak_traffic_rates(loads, rrh_ids, peak_time)
    rrh_loads = np.asarray([load_map[rrh_id] for rrh_id in rrh_ids], dtype=float)
    distance_limits = np.asarray(
        [
            AREA_LIMITS_KM[int(area_id)]
            for area_id in scenario["area_id"]
        ],
        dtype=float,
    )

    pool_ids = layout["bbu_pool"].astype(str).to_list()
    pool_areas = layout["bbu_area_id"].to_numpy(dtype=int)
    candidate_sites = scenario[[
        "rrh_id",
        "area_id",
        "latitude",
        "longitude",
    ]].copy()
    candidate_sites["easting_m"], candidate_sites["northing_m"] = (
        _project_coordinates(candidate_sites)
    ).T
    candidate_sites = candidate_sites.sort_values("rrh_id").reset_index(drop=True)
    candidate_area_ids = candidate_sites["area_id"].to_numpy(dtype=int)
    site_ids = candidate_sites["rrh_id"].astype(str).to_numpy()
    rrh_coordinates = _project_coordinates(scenario)
    site_coordinates = candidate_sites[
        ["easting_m", "northing_m"]
    ].to_numpy(dtype=float)
    distance_matrix = np.hypot(
        rrh_coordinates[:, np.newaxis, 0] - site_coordinates[np.newaxis, :, 0],
        rrh_coordinates[:, np.newaxis, 1] - site_coordinates[np.newaxis, :, 1],
    ) / 1000
    initial_positions = _position_ids(layout, candidate_sites)
    if len(set(initial_positions.tolist())) != POOL_COUNT:
        raise ValueError("Initial BBU positions must be unique.")
    if not np.array_equal(candidate_area_ids[initial_positions], pool_areas):
        raise ValueError("Initial positions must retain the existing area layout.")

    base_positions = initial_positions.copy()
    greedy_state = _greedy_assignment(
        base_positions,
        distance_matrix,
        distance_limits,
        rrh_loads,
        rrh_ids,
        pool_ids,
    )
    if greedy_state is None:
        raise ValueError("Existing positions leave an RRH without a feasible BBU.")

    history = [{
        "sweep": 0,
        "move": 0,
        "traffic_cv_pct": _score_assignment(greedy_state)[0],
        "mean_assigned_distance_km": _score_assignment(greedy_state)[1],
    }]
    current_positions = base_positions.copy()
    move_number = 0
    search_converged = False
    for sweep in range(1, MAX_SWEEPS + 1):
        changed_in_sweep = False
        sweep_pool_order = np.argsort(
            greedy_state["pool_loads_mbph"]
        )[::-1]
        for pool_index in sweep_pool_order:
            best_position = current_positions[pool_index]
            best_state = greedy_state
            best_score = _score_assignment(best_state)
            occupied = set(current_positions.tolist())
            # Keep each area's pool count fixed while testing new sites.
            area_candidates = np.flatnonzero(
                candidate_area_ids == pool_areas[pool_index]
            )
            for candidate_index in area_candidates:
                candidate_index = int(candidate_index)
                if (
                    candidate_index == current_positions[pool_index]
                    or candidate_index in occupied
                ):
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
                    abs(trial_score[0] - best_score[0])
                    <= IMPROVEMENT_TOLERANCE
                    and trial_score[1] < best_score[1] - 1e-6
                )
                if is_better or is_equal_but_closer:
                    best_position = candidate_index
                    best_state = trial_state
                    best_score = trial_score

            if best_position != current_positions[pool_index]:
                current_positions[pool_index] = best_position
                greedy_state = best_state
                move_number += 1
                changed_in_sweep = True
                history.append({
                    "sweep": sweep,
                    "move": move_number,
                    "traffic_cv_pct": best_score[0],
                    "mean_assigned_distance_km": best_score[1],
                })
        if not changed_in_sweep:
            search_converged = True
            break

    fixed_assignment = area_assignments[[
        "rrh_id",
        "assigned_bbu_pool",
        "assigned_distance_km",
    ]].copy()
    fixed_assignment["traffic_load_mbph"] = fixed_assignment["rrh_id"].map(
        load_map
    )
    optimized_assignment, records, refinement_moves = _refined_assignment(
        current_positions,
        distance_matrix,
        distance_limits,
        rrh_ids,
        pool_ids,
        load_map,
    )
    relocated_assignment = optimized_assignment.rename(columns={
        "bbu_pool_id": "assigned_bbu_pool",
        "distance_km": "assigned_distance_km",
        "feasible_pool_count": "num_connectable_bbu_pools",
    })
    relocated_assignment["traffic_load_mbph"] = relocated_assignment[
        "rrh_id"
    ].map(load_map)
    area_metadata = area_assignments.set_index("rrh_id")[[
        "rrh_area_id",
        "distance_limit_km",
    ]]
    relocated_assignment = relocated_assignment.join(
        area_metadata,
        on="rrh_id",
        validate="one_to_one",
    )
    if (
        relocated_assignment["assigned_distance_km"]
        > relocated_assignment["distance_limit_km"] + 1e-9
    ).any():
        raise ValueError("A relocated BBU assignment violates its area limit.")

    fixed_metrics = _pool_metrics(fixed_assignment, pool_ids, load_map)
    relocated_metrics = _pool_metrics(relocated_assignment, pool_ids, load_map)
    fixed_metrics.insert(0, "case", "Fixed positions")
    relocated_metrics.insert(0, "case", "Relocated positions")
    pool_comparison = pd.concat(
        [fixed_metrics, relocated_metrics],
        ignore_index=True,
    )
    fixed_summary = _summary_row(
        "Fixed positions",
        fixed_metrics,
        peak_time,
        network_peak_mb,
    )
    relocated_summary = _summary_row(
        "Relocated positions",
        relocated_metrics,
        peak_time,
        network_peak_mb,
    )
    summary = pd.DataFrame([fixed_summary, relocated_summary])

    new_layout = layout[["bbu_pool", "bbu_area_id"]].copy()
    new_layout["rrh_site_id"] = site_ids[current_positions]
    new_layout["latitude"] = candidate_sites["latitude"].to_numpy()[current_positions]
    new_layout["longitude"] = candidate_sites["longitude"].to_numpy()[current_positions]
    new_layout["easting_m"] = site_coordinates[current_positions, 0]
    new_layout["northing_m"] = site_coordinates[current_positions, 1]
    old_xy = layout.set_index("bbu_pool").loc[pool_ids][
        ["easting_m", "northing_m"]
    ].to_numpy(dtype=float)
    new_xy = new_layout[["easting_m", "northing_m"]].to_numpy(dtype=float)
    new_layout["movement_from_fixed_km"] = (
        np.linalg.norm(new_xy - old_xy, axis=1) / 1000
    )
    new_layout["peak_time"] = peak_time

    if not summary["traffic_cv_pct"].notna().all():
        raise ValueError("Experiment produced invalid traffic-balance metrics.")
    if len(relocated_assignment) != len(scenario):
        raise ValueError("The relocated solution must assign every RRH once.")
    if relocated_assignment["rrh_id"].duplicated().any():
        raise ValueError("The relocated solution contains duplicate RRH assignments.")

    summary_path = result_root / "relocation_summary_k35.csv"
    locations_path = result_root / "relocated_pool_locations_k35.csv"
    assignments_path = result_root / "relocated_rrh_assignments_k35.csv"
    comparison_path = result_root / "pool_load_comparison_k35.csv"
    history_path = result_root / "location_search_history_k35.csv"
    summary.to_csv(summary_path, index=False)
    new_layout.to_csv(locations_path, index=False)
    relocated_assignment.to_csv(assignments_path, index=False)
    pool_comparison.to_csv(comparison_path, index=False)
    pd.DataFrame(history).to_csv(history_path, index=False)

    pool_plot = _plot_pool_loads(
        pool_comparison,
        peak_time,
        output_root / "pool_load_before_after_relocation_k35.png",
    )
    location_plot = _plot_locations(
        candidate_sites,
        layout,
        new_layout,
        output_root / "fixed_vs_relocated_pool_locations_k35.png",
    )

    print(f"Global weekday peak: {peak_time}, {network_peak_mb / 1_000_000:.3f} TB/10 min.")
    print(
        f"Location-search moves: {move_number}; "
        f"converged: {search_converged}; final refinement moves: {refinement_moves}"
    )
    print(summary.to_string(index=False))
    print(f"Summary: {summary_path.resolve()}")
    print(f"New pool locations: {locations_path.resolve()}")
    print(f"New RRH assignments: {assignments_path.resolve()}")
    print(f"Pool-load comparison: {pool_plot.resolve()}")
    print(f"Location map: {location_plot.resolve()}")
    return {
        "peak_time": peak_time,
        "summary": summary,
        "pool_load_comparison": pool_comparison,
        "pool_locations": new_layout,
        "assignments": relocated_assignment,
        "history": pd.DataFrame(history),
        "outputs": [pool_plot, location_plot],
    }


if __name__ == "__main__":
    run_experiment()
