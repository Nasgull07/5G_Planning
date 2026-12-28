"""The same tables and figures of merit for every solution, whatever the method."""

import numpy as np
import pandas as pd

from .placement import TOLERANCE_M, coefficient_of_variation
from .scenario import TIMES, project


def describe(sites, demand, limits_km, k, method, pools, assigned):
    """Summary row, pools table and assignments table of one solution."""
    xy, zones = project(sites), sites["zone"].to_numpy()
    dist_km = np.linalg.norm(xy[:, None] - xy[pools][None], axis=2) / 1000
    limit = np.asarray(limits_km, dtype=float)[zones]
    distance = dist_km[np.arange(len(sites)), assigned]
    options = (dist_km <= limit[:, None] + TOLERANCE_M / 1000).sum(axis=1)

    peak = int(np.argmax(demand.sum(axis=0)))
    load = np.bincount(assigned, weights=demand[:, peak], minlength=k)
    count = np.bincount(assigned, minlength=k)
    names = np.array([f"BBU_{number:02d}" for number in range(1, k + 1)])

    summary = {
        "k": k,
        "method": method,
        "mean_distance_km": distance.mean(),
        "p95_distance_km": np.percentile(distance, 95),
        "max_distance_km": distance.max(),
        "traffic_cv_pct": coefficient_of_variation(load),
        "max_to_mean_load": load.max() / load.mean(),
        "max_load_gb": load.max(),
        "rrh_std": count.std(),
        "rrh_min": count.min(),
        "rrh_max": count.max(),
        "over_limit": int((distance > limit + TOLERANCE_M / 1000).sum()),
        "single_option": int((options == 1).sum()),
        "peak_time": TIMES[peak],
    }
    host = sites.iloc[pools]
    pool_table = pd.DataFrame({
        "k": k, "method": method, "pool": names,
        "zone": host["zone"].to_numpy(), "site_id": host["rrh_id"].to_numpy(),
        "latitude": host["latitude"].to_numpy(), "longitude": host["longitude"].to_numpy(),
        "rrh_count": count, "peak_load_gb": load,
    })
    assignment_table = pd.DataFrame({
        "k": k, "method": method, "rrh_id": sites["rrh_id"], "pool": names[assigned],
        "distance_km": distance, "limit_km": limit, "options": options,
    })
    return summary, pool_table, assignment_table


def cv_through_day(assignments, demand):
    """Traffic CV between pools at each 10-minute step; rows of both inputs are aligned."""
    codes = pd.factorize(assignments["pool"])[0]
    loads = np.zeros((codes.max() + 1, demand.shape[1]))
    np.add.at(loads, codes, demand)
    return coefficient_of_variation(loads)
