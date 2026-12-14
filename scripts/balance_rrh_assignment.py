#!/usr/bin/env python3
"""Balance RRH counts or traffic load across fixed, delay-feasible pools."""

import argparse
from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean, pstdev

if __package__:
    from .analyze_traffic_load import (CATEGORIES, SCENARIOS, aggregate_load, flag, load_profiles,
                                      location, match_traffic, number, read_csv, unique_index, validate_links)
else:
    from analyze_traffic_load import (CATEGORIES, SCENARIOS, aggregate_load, flag, load_profiles,
                                     location, match_traffic, number, read_csv, unique_index, validate_links)


ROOT = Path(__file__).resolve().parent.parent


def input_paths(k, s, root=ROOT):
    if k < 1 or s < 0:
        raise ValueError("K must be positive and S nonnegative")
    tag = f"k{k}" + (f"_s{s}" if s else "")
    directory = root / "output/delay"
    paths = [directory / f"rrh_delay_{tag}_summary.csv",
             directory / f"rrh_pool_{tag}_links.csv"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input CSV(s):\n" + "\n".join(missing))
    return *paths, tag


def load_inputs(summary_path, links_path, k, s):
    rows = read_csv(summary_path, {
        "rrh_id", "latitude", "longitude", "is_synthetic", "service_status",
        "best_feasible_bbu_pool", "feasible_pool_count", "feasible_pools",
    })
    rrhs = unique_index(rows, "rrh_id")
    coordinates = [location(row) for row in rows]
    if len(set(coordinates)) != len(rows):
        raise ValueError("Duplicate RRH coordinates at 8 decimal places")
    if sum(flag(row["is_synthetic"]) for row in rows) != s:
        raise ValueError("S does not match the delay summary")
    links = read_csv(links_path, {
        "rrh_id", "bbu_pool", "distance_km", "rtt_us", "is_feasible", "is_best_feasible",
    })
    for row in links:
        number(row["distance_km"], "Link distance")
    pools = validate_links(rrhs, links, k)
    return rrhs, pools, {(row["rrh_id"], row["bbu_pool"]): row for row in links}


def balance_by_count(rrhs, pools, links):
    """Greedy count balancing, not a globally optimal min-variance solver.

    Assign singleton options first. Sort flexible RRHs by increasing number
    of feasible pools, then RRH ID. Choose the least populated feasible pool,
    breaking ties by distance and pool ID. Unserved RRHs remain unserved.
    """
    return _balance(rrhs, pools, links)


def balance_by_load(rrhs, pools, links, rrh_loads):
    """Singletons first, then fewest options and decreasing demand.

    Choose the currently least loaded feasible pool, breaking ties by distance
    and pool ID. There is no capacity ceiling or processing-card rounding.
    """
    if set(rrh_loads) != set(rrhs):
        raise ValueError("A traffic load is required for every RRH")
    rrh_loads = {identifier: number(value, "RRH load") for identifier, value in rrh_loads.items()}
    return _balance(rrhs, pools, links, rrh_loads)


def _balance(rrhs, pools, links, rrh_loads=None):
    pools = sorted(pools)
    options = {identifier: [pool for pool in pools if flag(links[identifier, pool]["is_feasible"])]
               for identifier in rrhs}
    fixed = sorted(identifier for identifier in rrhs if len(options[identifier]) == 1)
    flexible = sorted((identifier for identifier in rrhs if len(options[identifier]) > 1),
                      key=lambda identifier: (len(options[identifier]),
                                              -rrh_loads[identifier] if rrh_loads is not None else 0,
                                              identifier))
    totals = Counter({pool: 0 for pool in pools})
    assignments, stages, orders = {}, {}, {}
    for order, identifier in enumerate(fixed + flexible, start=1):
        selected = min(options[identifier], key=lambda pool: (
            totals[pool], float(links[identifier, pool]["distance_km"]), pool))
        assignments[identifier] = selected
        stages[identifier] = ("fixed" if len(options[identifier]) == 1 else
                              "load" if rrh_loads is not None else "count")
        orders[identifier] = order
        totals[selected] += rrh_loads[identifier] if rrh_loads is not None else 1
        if not math.isfinite(totals[selected]):
            raise ValueError("Pool load overflow")
    for identifier in rrhs:
        if not options[identifier]:
            assignments[identifier], stages[identifier], orders[identifier] = "", "unserved", ""
    # Check coverage and feasibility before anything can be written.
    if sum(bool(pool) for pool in assignments.values()) != sum(bool(value) for value in options.values()):
        raise RuntimeError("Assigned RRH count does not match the feasible RRHs")
    for identifier, pool in assignments.items():
        if (pool and pool not in options[identifier]) or (options[identifier] and not pool):
            raise RuntimeError(f"Invalid balanced assignment for {identifier}")
    return assignments, stages, orders


def result_tables(rrhs, pools, links, assignments, stages, orders):
    details = []
    for identifier in sorted(rrhs):
        rrh = rrhs[identifier]
        original = rrh["best_feasible_bbu_pool"]
        balanced = assignments[identifier]
        before = links[identifier, original] if original else None
        after = links[identifier, balanced] if balanced else None
        details.append(dict(
            rrh_id=identifier, latitude=rrh["latitude"], longitude=rrh["longitude"],
            is_synthetic=rrh["is_synthetic"],
            delay_bbu_pool=original, balanced_bbu_pool=balanced,
            delay_distance_km=before["distance_km"] if before else "",
            balanced_distance_km=after["distance_km"] if after else "",
            delay_rtt_us=before["rtt_us"] if before else "",
            balanced_rtt_us=after["rtt_us"] if after else "",
            feasible_pool_count=rrh["feasible_pool_count"],
            service_status="served" if balanced else "unserved",
            changed_assignment=original != balanced,
            assignment_stage=stages[identifier], assignment_order=orders[identifier],
        ))
    summaries = []
    for pool in sorted(pools):
        before = [r for r in details if r["delay_bbu_pool"] == pool]
        after = [r for r in details if r["balanced_bbu_pool"] == pool]
        incoming = sum(r["changed_assignment"] for r in after)
        outgoing = sum(r["changed_assignment"] for r in before)
        summaries.append(dict(
            bbu_pool=pool, delay_rrh_count=len(before), balanced_rrh_count=len(after),
            delta_rrh_count=len(after)-len(before),
            fixed_rrh_count=sum(r["assignment_stage"] == "fixed" for r in after),
            flexible_rrh_count=sum(r["assignment_stage"] in {"count", "load"} for r in after),
            incoming_rrh_count=incoming, outgoing_rrh_count=outgoing,
        ))
    return details, summaries


def select_time(hour, hours, offered):
    if hour == "peak":
        return max(range(len(hours)), key=lambda i: offered[i])
    value = number(hour, "Hour")
    if value >= 24:
        raise ValueError("Hour must be within [0, 24)")
    index = min(range(len(hours)), key=lambda i: abs(hours[i] - value))
    if not math.isclose(hours[index], value, rel_tol=0, abs_tol=1e-7):
        raise ValueError("Hour must match a profile sample (10-minute intervals in traffic.csv)")
    return index


def hour_tag(hour):
    seconds = round(hour * 3600)
    h, seconds = divmod(seconds, 3600)
    m, seconds = divmod(seconds, 60)
    return f"h{h:02d}{m:02d}" + (f"{seconds:02d}" if seconds else "")


def prepare_loads(rrhs, pools, args):
    if any(value is None for value in (args.rpm, args.opm, args.xpm)):
        raise ValueError("--method load requires --rpm, --opm and --xpm (per-RRH peaks in MBph)")
    traffic = read_csv(args.traffic, {"rrh_id", "latitude", "longitude", "is_synthetic", "traffic_category"})
    match_traffic(list(rrhs.values()), traffic, args.synthetic_count)
    hours, profiles, columns = load_profiles(args.profiles, args.day, args.rw)
    peaks = dict(zip(CATEGORIES, (args.rpm, args.opm, args.xpm)))
    baseline, _ = aggregate_load(rrhs, pools, profiles, peaks)
    index = select_time(args.hour, hours, baseline[args.scenario]["offered"])
    effective_categories = {
        identifier: (row["traffic_category"] if args.scenario == "assigned_mix" else
                     "Residential" if args.scenario == "all_residential" else "Office")
        for identifier, row in rrhs.items()
    }
    rrh_loads = {identifier: peaks[category] * profiles[category][index]
                 for identifier, category in effective_categories.items()}
    return rrh_loads, effective_categories, hours[index], columns


def add_load_results(details, summaries, rrhs, rrh_loads, effective_categories):
    for row in details:
        identifier = row["rrh_id"]
        row.update(traffic_rrh_id=rrhs[identifier]["traffic_rrh_id"],
                   traffic_category=rrhs[identifier]["traffic_category"],
                   effective_traffic_category=effective_categories[identifier], load_mbph=rrh_loads[identifier])
    for row in summaries:
        pool = row["bbu_pool"]
        before = math.fsum(r["load_mbph"] for r in details if r["delay_bbu_pool"] == pool)
        after = math.fsum(r["load_mbph"] for r in details if r["balanced_bbu_pool"] == pool)
        row.update(delay_load_mbph=before, balanced_load_mbph=after, delta_load_mbph=after-before)
    expected = math.fsum(r["load_mbph"] for r in details if r["service_status"] == "served")
    if not math.isclose(math.fsum(r["balanced_load_mbph"] for r in summaries), expected):
        raise RuntimeError("Served traffic was not conserved")


def load_parameters(args, hour, columns, details, inputs):
    record = dict(method=args.method, k=args.k_pools, s=args.synthetic_count, scenario=args.scenario,
                  requested_hour=args.hour, analysis_hour=hour, day=args.day, unit="MBph",
                  rpm=args.rpm, opm=args.opm, xpm=args.xpm, rw=args.rw,
                  residential_profile=columns[0], office_profile=columns[1],
                  mixed_profile="rw*Residential+(1-rw)*Office; normalized to peak 1",
                  peaks_basis="simulation assumptions, not measurements",
                  offered_load_mbph=math.fsum(r["load_mbph"] for r in details),
                  unserved_load_mbph=math.fsum(r["load_mbph"] for r in details if r["service_status"] == "unserved"))
    for label, path in inputs.items():
        record[f"{label}_input"] = str(path.resolve())
        record[f"{label}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def print_summary(details, summaries, method="count"):
    served = sum(row["service_status"] == "served" for row in details)
    fixed = sum(row["assignment_stage"] == "fixed" for row in details)
    changed = sum(row["changed_assignment"] for row in details)
    print(f"RRHs: {len(details)} | Served: {served} | Unserved: {len(details)-served}")
    print(f"Fixed assignments: {fixed} | Changed from delay: {changed}")
    print(f"Method: greedy {method} balancing; pool locations and feasible links are unchanged")
    for label, field in (("Delay RRH count", "delay_rrh_count"), ("Balanced RRH count", "balanced_rrh_count")):
        values = [row[field] for row in summaries]
        average = mean(values)
        deviation = pstdev(values)
        cv = deviation / average if average else 0
        print(f"{label}: min={min(values)}, max={max(values)}, mean={average:.3f}, "
              f"std={deviation:.3f}, CV={cv:.6f}")
    if method == "load":
        for label, field in (("Delay load", "delay_load_mbph"), ("Balanced load", "balanced_load_mbph")):
            values = [row[field] for row in summaries]
            average, deviation = mean(values), pstdev(values)
            cv = deviation / average if average else 0
            print(f"{label} (MBph): min={min(values):.6f}, max={max(values):.6f}, "
                  f"mean={average:.6f}, std={deviation:.6f}, CV={cv:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", "--k-pools", type=int, required=True)
    parser.add_argument("-s", "--synthetic-count", type=int, default=0)
    parser.add_argument("--method", choices=("count", "load"), default="count")
    for peak in ("rpm", "opm", "xpm"):
        parser.add_argument(f"--{peak}", type=float, help="Assumed per-RRH peak in MBph (required for load)")
    parser.add_argument("--rw", type=float, default=.5)
    parser.add_argument("--day", choices=("mon", "tue", "wed", "thu", "fri", "sat", "sun"), default="mon")
    parser.add_argument("--hour", default="peak", help="peak or decimal hour present in the profiles, e.g. 8, 15, 21")
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), default="assigned_mix")
    parser.add_argument("--traffic", type=Path, default=ROOT / "data/processed/scenario_sites_traffic_random.csv")
    parser.add_argument("--profiles", type=Path, default=ROOT / "data/input/traffic.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/balancing")
    args = parser.parse_args()
    try:
        summary_path, links_path, tag = input_paths(args.k_pools, args.synthetic_count)
        rrhs, pools, links = load_inputs(summary_path, links_path, args.k_pools, args.synthetic_count)
        if args.method == "load":
            rrh_loads, effective, hour, columns = prepare_loads(rrhs, pools, args)
            assignments, stages, orders = balance_by_load(rrhs, pools, links, rrh_loads)
            experiment = f"load_{hour_tag(hour)}"
            if args.scenario != "assigned_mix":
                experiment += f"_{args.scenario}"
        else:
            if any(value is not None for value in (args.rpm, args.opm, args.xpm)):
                raise ValueError("Peak arguments require --method load")
            assignments, stages, orders = balance_by_count(rrhs, pools, links)
            experiment = "count"
        details, summaries = result_tables(rrhs, pools, links, assignments, stages, orders)
        inputs = dict(summary=summary_path, links=links_path)
        paths = [args.output_dir / f"rrh_balance_{tag}_{experiment}_assignments.csv",
                 args.output_dir / f"bbu_balance_{tag}_{experiment}_summary.csv"]
        if args.method == "load":
            add_load_results(details, summaries, rrhs, rrh_loads, effective)
            inputs.update(traffic=args.traffic, profiles=args.profiles)
            parameters = load_parameters(args, hour, columns, details, inputs)
            paths.append(args.output_dir / f"balance_{tag}_{experiment}_parameters.csv")
        if any(path.resolve() in {p.resolve() for p in inputs.values()} for path in paths):
            raise ValueError("Output paths must not overwrite inputs")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(paths[0], details)
        write_csv(paths[1], summaries)
        if args.method == "load":
            write_csv(paths[2], [parameters])
    except (OSError, ValueError, RuntimeError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    if args.method == "load":
        print(f"Analysis hour: {hour:.6g} | Scenario: {args.scenario} | Unit: MBph")
        print(f"Assumed peaks: rpm={args.rpm:g}, opm={args.opm:g}, xpm={args.xpm:g}; rw={args.rw:g}")
    print_summary(details, summaries, args.method)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
