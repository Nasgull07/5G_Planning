"""Step 3: choose BBU pool sites and assign every RRH to one pool.

Every pool sits on an RRH site, so a solution is two arrays:
  pools     index of the RRH that hosts each pool, shape (K,)
  assigned  position in `pools` of the pool serving each RRH, shape (N,)
Distances and limits are in metres. Each RRH's limit is the one of its own zone.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

METHODS = {
    "nearest": "Nearest",
    "rrh_count": "RRH balance",
    "traffic": "Traffic balance",
    "relocated": "Traffic + relocation",
    "mux": "Multiplexing gain",
    "mux_relocated": "Multiplexing + relocation",
}
TOLERANCE_M = 1e-6


class Infeasible(ValueError):
    """The requested K cannot cover every RRH within its distance limit."""


def zone_quotas(zones, k):
    """Split K between the two zones in proportion to their RRHs."""
    n0, n1 = np.bincount(zones, minlength=2).tolist()
    if not 1 <= k <= n0 + n1:
        raise Infeasible(f"K={k} must be between 1 and the number of RRHs ({n0 + n1}).")
    lowest = max(k - n1, 1 if n0 and k > 1 else 0)
    highest = min(n0, k - 1 if n1 and k > 1 else k)
    first = min(max(round(k * n0 / (n0 + n1)), lowest), highest)
    return [first, k - first]


# ---------------------------------------------------------------- choosing sites

def _best_and_second(D, selected):
    to_pools = D[:, selected]
    slot = np.argmin(to_pools, axis=1)
    best = to_pools[np.arange(len(D)), slot]
    second = np.partition(to_pools, 1, axis=1)[:, 1] if len(selected) > 1 else np.full(len(D), np.inf)
    return slot, best, second


def _largest_gains(nearest, D, candidates, capacity):
    """Distance saved by each candidate, counting only the RRHs one pool would hold."""
    base = np.where(np.isfinite(nearest), nearest, 1e6)
    gains = np.maximum(0.0, base[:, None] - D[:, candidates])
    if len(gains) > capacity:
        gains = np.partition(gains, len(gains) - capacity, axis=0)[-capacity:]
    return gains.sum(axis=0)


def _open_candidates(zones, quotas, selected):
    used = np.bincount(zones[selected], minlength=2) if selected else np.zeros(2, dtype=int)
    is_open = used[zones] < np.asarray(quotas)[zones]
    is_open[selected] = False
    return np.flatnonzero(is_open)


def _initial_sites(D, zones, quotas, balanced):
    capacity = int(np.ceil(len(D) / sum(quotas)))
    selected, nearest = [], np.full(len(D), np.inf)
    for _ in range(sum(quotas)):
        candidates = _open_candidates(zones, quotas, selected)
        if balanced:
            choice = np.argmax(_largest_gains(nearest, D, candidates, capacity))
        else:
            choice = np.argmin(np.minimum(nearest[:, None], D[:, candidates]).sum(axis=0))
        selected.append(int(candidates[choice]))
        nearest = np.minimum(nearest, D[:, selected[-1]])
    return np.array(selected)


def _covering_sites(D, zones, quotas, limits):
    """Greedy cover: take the sites that bring most uncovered RRHs within their limit."""
    capacity = int(np.ceil(len(D) / sum(quotas)))
    selected, nearest = [], np.full(len(D), np.inf)
    for _ in range(sum(quotas)):
        candidates = _open_candidates(zones, quotas, selected)
        uncovered = nearest > limits
        if uncovered.any():
            covered = np.count_nonzero(D[uncovered][:, candidates] <= limits[uncovered, None], axis=0)
            if covered.max() > 0:
                candidates = candidates[covered == covered.max()]
        selected.append(int(candidates[np.argmax(_largest_gains(nearest, D, candidates, capacity))]))
        nearest = np.minimum(nearest, D[:, selected[-1]])
    return np.array(selected) if (nearest <= limits).all() else None


def _exact_covering_sites(D, zones, quotas, limits):
    """Integer program: any set of sites that meets the quotas and covers every RRH."""
    coverage = csr_matrix((D <= limits[:, None] + TOLERANCE_M).astype(float))
    membership = csr_matrix(np.vstack([zones == 0, zones == 1]).astype(float))
    n = len(D)
    result = milp(
        c=np.zeros(n),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            vstack((coverage, membership), format="csr"),
            np.concatenate((np.ones(n), quotas)),
            np.concatenate((np.full(n, np.inf), quotas)),
        ),
        options={"time_limit": 120},
    )
    if result.x is None:
        reason = (
            "no placement exists"
            if result.status == 2
            else "no placement was found in 120 s"
        )
        raise Infeasible(
            f"K={sum(quotas)}: {reason} that covers every RRH with {quotas[0]} pools in Barcelona "
            f"and {quotas[1]} in the rest of the area. Increase K or the distance limits."
        )
    return np.flatnonzero(result.x > 0.5)


def _swap_for_distance(D, selected, zones, limits=None, max_iterations=100):
    """Move pools one at a time while the total nearest-pool distance goes down."""
    for _ in range(max_iterations):
        slot, best, second = _best_and_second(D, selected)
        cost = best.sum()
        move = None
        for i, site in enumerate(selected):
            candidates = np.setdiff1d(np.flatnonzero(zones == zones[site]), selected)
            trial = np.minimum(np.where(slot == i, second, best)[:, None], D[:, candidates])
            accepted = trial.sum(axis=0) < cost - 1e-6
            if limits is not None:
                accepted &= (trial <= limits[:, None]).all(axis=0)
            if accepted.any():
                move = i, candidates[np.argmax(accepted)]
                break
        if move is None:
            break
        selected[move[0]] = move[1]
    return selected


def _balance_score(dist, selected, limits, weight):
    """Estimated distance plus RRH-count imbalance after shedding load from full pools."""
    n, k = dist.shape
    rows = np.arange(n)
    assigned = np.argmin(dist, axis=1)
    assigned[selected] = np.arange(k)
    loads = np.bincount(assigned, minlength=k)
    capacity = int(np.ceil(n / k))
    allowed = dist <= limits[:, None]
    allowed[selected] = False

    for _ in range(2):
        full, spare = np.flatnonzero(loads > capacity), np.flatnonzero(loads < capacity)
        if not len(full) or not len(spare):
            break
        options = np.where(allowed[:, spare], dist[:, spare], np.inf)
        slot = np.argmin(options, axis=1)
        target_distance, target = options[rows, slot], spare[slot]
        for pool in full[np.argsort(-loads[full])]:
            movable = np.flatnonzero((assigned == pool) & np.isfinite(target_distance))
            for rrh in movable[np.argsort(target_distance[movable] - dist[movable, pool])]:
                if loads[pool] <= capacity:
                    break
                if loads[target[rrh]] < capacity:
                    assigned[rrh] = target[rrh]
                    loads[pool] -= 1
                    loads[target[rrh]] += 1
    return dist[rows, assigned].sum() + weight * ((loads - n / k) ** 2).sum()


def _swap_for_balance(D, selected, zones, limits, weight, max_iterations=15, neighbours=25):
    """Move pools to nearby sites while distance plus weighted imbalance improves."""
    score = _balance_score(D[:, selected], selected, limits, weight)
    for _ in range(max_iterations):
        slot, best, second = _best_and_second(D, selected)
        loads = np.bincount(slot, minlength=len(selected))
        improved = False
        for i in np.argsort(-np.abs(loads - len(D) / len(selected))):
            site = selected[i]
            candidates = np.flatnonzero(zones == zones[site])
            orphans = np.where(slot == i, second, best) > limits
            candidates = candidates[(D[orphans][:, candidates] <= limits[orphans, None]).all(axis=0)]
            candidates = candidates[np.argsort(D[site, candidates])[:neighbours]]

            choice, choice_score = None, score - 1e-4
            for candidate in candidates:
                if candidate in selected:
                    continue
                trial = selected.copy()
                trial[i] = candidate
                trial_score = _balance_score(D[:, trial], trial, limits, weight)
                if trial_score < choice_score:
                    choice, choice_score = candidate, trial_score
            if choice is not None:
                selected[i], score, improved = choice, choice_score, True
                break
        if not improved:
            break
    return selected


def place_pools(D, zones, quotas, limits, balance_weight=0.0):
    """Zoned k-median placement; balance_weight > 0 also evens out RRHs per pool."""
    balanced = balance_weight > 0
    selected = _swap_for_distance(D, _initial_sites(D, zones, quotas, balanced), zones)
    if (D[:, selected].min(axis=1) > limits).any():
        selected = _covering_sites(D, zones, quotas, limits)
        if selected is None:
            selected = _exact_covering_sites(D, zones, quotas, limits)
    selected = _swap_for_distance(D, selected, zones, limits)
    if balanced:
        selected = _swap_for_balance(D, selected, zones, limits, balance_weight)
    return selected


# ---------------------------------------------------------------- assigning RRHs

def assign_by_count(dist, limits, pools):
    """Even out RRHs per pool along the cheapest chains of moves (Bellman-Ford)."""
    k = len(pools)
    assigned = np.argmin(dist, axis=1)
    loads = np.bincount(assigned, minlength=k)
    movable = dist <= limits[:, None]
    movable[pools] = False  # the RRH hosting a pool stays on it
    rrhs, targets = np.nonzero(movable)

    while loads.max() - loads.min() > 1:
        sources = assigned[rrhs]
        extra = dist[rrhs, targets] - dist[rrhs, sources]
        order = np.argsort(extra)[::-1]
        order = order[(sources != targets)[order]]
        cost = np.full((k, k), np.inf)
        carrier = np.full((k, k), -1)
        # Written from dearest to cheapest, so the cheapest move of each pair remains.
        cost[sources[order], targets[order]] = extra[order]
        carrier[sources[order], targets[order]] = rrhs[order]

        moved = False
        for source in np.argsort(-loads):
            path_cost, parent = np.full(k, np.inf), np.full(k, -1)
            path_cost[source] = 0.0
            for _ in range(k - 1):
                through = path_cost[:, None] + cost
                previous = np.argmin(through, axis=0)
                value = through[previous, np.arange(k)]
                better = value < path_cost - 1e-9
                if not better.any():
                    break
                path_cost[better], parent[better] = value[better], previous[better]
            reachable = np.flatnonzero((loads <= loads[source] - 2) & np.isfinite(path_cost))
            if not len(reachable):
                continue
            target = end = min(reachable, key=lambda pool: (loads[pool], path_cost[pool]))
            while target != source:
                assigned[carrier[parent[target], target]] = target
                target = parent[target]
            loads[source] -= 1
            loads[end] += 1
            moved = True
            break
        if not moved:
            break
    return assigned


def _traffic_order(dist, options, load, id_rank):
    """RRHs with one option first, then fewest options, most traffic, shortest link."""
    forced = options == 1
    return np.lexsort((
        id_rank,
        np.where(forced, 0, dist.min(axis=1)),
        np.where(forced, 0, -load),
        options,
    ))


def assign_by_traffic(dist, limits, load, id_rank):
    """Give each RRH to its least-loaded feasible pool; None if some RRH has no pool."""
    feasible = dist <= limits[:, None] + TOLERANCE_M
    options = feasible.sum(axis=1)
    if not options.all():
        return None
    # Plain lists: this runs thousands of times while relocating pools.
    pool_of, length = np.nonzero(feasible)[1].tolist(), dist[feasible].tolist()
    ends = np.cumsum(options).tolist()
    weight = load.tolist()
    pool_load = [0] * dist.shape[1]
    assigned = [0] * len(dist)
    for rrh in _traffic_order(dist, options, load, id_rank).tolist():
        start = ends[rrh - 1] if rrh else 0
        link = min(range(start, ends[rrh]), key=lambda i: (pool_load[pool_of[i]], length[i], pool_of[i]))
        assigned[rrh] = pool_of[link]
        pool_load[pool_of[link]] += weight[rrh]
    return np.array(assigned)


def refine_by_traffic(dist, limits, load, id_rank, assigned, max_sweeps=10):
    """Move single RRHs while that lowers the sum of squared pool loads."""
    assigned = assigned.copy()
    feasible = dist <= limits[:, None] + TOLERANCE_M
    options = feasible.sum(axis=1)
    order = [r for r in _traffic_order(dist, options, load, id_rank) if options[r] > 1 and load[r] > 0]
    pool_load = np.bincount(assigned, weights=load, minlength=dist.shape[1])
    for _ in range(max_sweeps):
        changed = False
        for rrh in order:
            source, weight = assigned[rrh], load[rrh]
            moves = [
                (weight * (pool_load[pool] - pool_load[source] + weight), dist[rrh, pool], pool)
                for pool in np.flatnonzero(feasible[rrh])
                if pool != source
            ]
            gain, _, target = min(moves)
            if gain < 0:
                assigned[rrh] = target
                pool_load[source] -= weight
                pool_load[target] += weight
                changed = True
        if not changed:
            break
    return assigned


def assign_by_multiplexing(dist, limits, demand, id_rank):
    """Maximise Multiplexing Gain (Monteiro 2016, fig. 3.8): group RRHs whose peaks do not coincide.

    The pool with the lowest gain takes the RRH that raises it most, until no pool improves;
    each RRH left then joins the pool where the gain ends up highest.
    """
    feasible = dist <= limits[:, None] + TOLERANCE_M
    options = feasible.sum(axis=1)
    peaks, k = demand.max(axis=1), dist.shape[1]
    profile = np.zeros((k, demand.shape[1]), dtype=demand.dtype)
    peak_sum, gain = np.zeros(k, dtype=demand.dtype), np.zeros(k)
    assigned = np.full(len(dist), -1)

    def trial(rrhs, pools):
        pool_peaks = (profile[pools] + demand[rrhs]).max(axis=1)
        return ((peak_sum[pools] + peaks[rrhs]) / pool_peaks).round(12), pool_peaks

    def add(rrh, pool):
        assigned[rrh] = pool
        profile[pool] += demand[rrh]
        peak_sum[pool] += peaks[rrh]
        gain[pool] = peak_sum[pool] / profile[pool].max()

    for rrh in np.flatnonzero(options == 1):
        add(rrh, np.argmax(feasible[rrh]))

    is_open = np.ones(k, dtype=bool)
    while True:
        waiting = feasible & (assigned < 0)[:, None]
        count = waiting.sum(axis=0)
        is_open &= count > 0
        if not is_open.any():
            break
        pool = min(np.flatnonzero(is_open), key=lambda p: (gain[p], count[p]))
        rrhs = np.flatnonzero(waiting[:, pool])
        gains, _ = trial(rrhs, [pool])
        best = np.lexsort((-peaks[rrhs], dist[rrhs, pool], -gains))[0]
        if gains[best] > gain[pool] + 1e-12:
            add(rrhs[best], pool)
        else:
            is_open[pool] = False

    for rrh in _traffic_order(dist, options, peaks, id_rank):
        if assigned[rrh] < 0:
            pools = np.flatnonzero(feasible[rrh])
            gains, pool_peaks = trial([rrh], pools)
            add(rrh, pools[np.lexsort((dist[rrh, pools], pool_peaks, -gains))[0]])
    return assigned


def coefficient_of_variation(loads):
    """Population CV in %, along the first axis."""
    return np.std(loads, axis=0) / np.mean(loads, axis=0) * 100


def load_through_day(assigned, demand, k):
    """Traffic of each pool at each 10-minute step, shape (K, 144)."""
    loads = np.zeros((k, demand.shape[1]))
    np.add.at(loads, assigned, demand)
    return loads


def peaks_by_pool(assigned, demand, k):
    """Sum of the separate peaks of each pool's RRHs, and the peak of the pool itself."""
    rrh_peaks = np.bincount(assigned, weights=demand.max(axis=1), minlength=k)
    return rrh_peaks, load_through_day(assigned, demand, k).max(axis=1)


def _traffic_score(limits, load, id_rank, k):
    def score(dist):
        assigned = assign_by_traffic(dist, limits, load, id_rank)
        loads = np.bincount(assigned, weights=load, minlength=k)
        return assigned, coefficient_of_variation(loads), loads
    return score


def _multiplexing_score(limits, demand, id_rank, k):
    def score(dist):
        assigned = assign_by_multiplexing(dist, limits, demand, id_rank)
        rrh_peaks, pool_peaks = peaks_by_pool(assigned, demand, k)
        # An empty pool counts as gain 0, so it is the first one to be moved.
        return assigned, -rrh_peaks.sum() / pool_peaks.sum(), -rrh_peaks / np.maximum(pool_peaks, 1)
    return score


def relocate_pools(D, zones, limits, id_rank, pools, score, tolerance, max_sweeps, on_step=lambda: None):
    """Move pools to other RRH sites of their zone while the score goes down.

    `score` takes the RRH-to-pool distances and returns the assignment, its score and how badly each
    pool does. The worst pools move first; equal scores are settled by the shorter mean distance.
    """
    def evaluate(sites):
        dist = D[:, sites]
        assigned, value, badness = score(dist)
        return value, dist[np.arange(len(D)), assigned].mean(), badness

    by_id = np.argsort(id_rank)
    pools = pools.copy()
    current = evaluate(pools)
    for _ in range(max_sweeps):
        changed = False
        for i in np.argsort(current[2])[::-1]:
            on_step()
            # RRHs that only this pool can serve must stay within reach of the new site.
            others = np.delete(pools, i)
            orphans = (D[:, others] > limits[:, None] + TOLERANCE_M).all(axis=1)
            best_site, best = pools[i], current
            for site in by_id[zones[by_id] == zones[pools[i]]]:
                if site in pools or (D[orphans, site] > limits[orphans] + TOLERANCE_M).any():
                    continue
                trial_pools = pools.copy()
                trial_pools[i] = site
                trial = evaluate(trial_pools)
                if trial[0] < best[0] - tolerance or (
                    abs(trial[0] - best[0]) <= tolerance and trial[1] < best[1] - 1e-3
                ):
                    best_site, best = site, trial
            if best_site != pools[i]:
                pools[i], current, changed = best_site, best, True
        if not changed:
            break
    return pools


# ---------------------------------------------------------------- entry point

def solve(xy, zones, limits_km, demand, ids, k, methods, balance_weight=150.0, on_step=lambda message: None):
    """Yield (method, pools, assigned) for each requested method, in METHODS order."""
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    limits = np.asarray(limits_km, dtype=float)[zones] * 1000
    quotas = zone_quotas(zones, k)
    id_rank = np.argsort(np.argsort(np.asarray(ids, dtype=str), kind="stable"))
    # Whole kB: sums are exact, so ties between equal pools never depend on rounding noise.
    demand = np.rint(np.asarray(demand) * 1e6).astype(np.int64)
    load = demand[:, demand.sum(axis=0).argmax()]

    def in_order(pools):
        return pools[np.lexsort((id_rank[pools], zones[pools]))]

    if "nearest" in methods:
        on_step(f"K={k} · {METHODS['nearest']}")
        pools = in_order(place_pools(D, zones, quotas, limits))
        yield "nearest", pools, np.argmin(D[:, pools], axis=1)

    if not set(methods) - {"nearest"}:
        return
    # The other methods share the same starting sites.
    on_step(f"K={k} · {METHODS['rrh_count']}")
    pools = in_order(place_pools(D, zones, quotas, limits, balance_weight))
    if "rrh_count" in methods:
        yield "rrh_count", pools, assign_by_count(D[:, pools], limits, pools)

    for method in ("traffic", "relocated"):
        if method not in methods:
            continue
        message = f"K={k} · {METHODS[method]}"
        on_step(message)
        sites = pools
        if method == "relocated":
            score = _traffic_score(limits, load, id_rank, k)
            sites = relocate_pools(D, zones, limits, id_rank, pools, score, 1e-5, 10, lambda: on_step(message))
        dist = D[:, sites]
        assigned = assign_by_traffic(dist, limits, load, id_rank)
        yield method, sites, refine_by_traffic(dist, limits, load, id_rank, assigned)

    for method in ("mux", "mux_relocated"):
        if method not in methods:
            continue
        message = f"K={k} · {METHODS[method]}"
        on_step(message)
        sites = pools
        if method == "mux_relocated":
            score = _multiplexing_score(limits, demand, id_rank, k)
            sites = relocate_pools(D, zones, limits, id_rank, pools, score, 1e-9, 3, lambda: on_step(message))
        yield method, sites, assign_by_multiplexing(D[:, sites], limits, demand, id_rank)
