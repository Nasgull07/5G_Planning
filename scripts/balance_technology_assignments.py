#!/usr/bin/env python3
"""Run count and load balancing for the independent technology experiment."""
import argparse
import csv

if __package__:
    from . import technology_traffic as tech
else:
    import technology_traffic as tech


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-k", "--k-pools", type=int, required=True)
    parser.add_argument("-s", "--synthetic-count", type=int, default=0)
    parser.add_argument("--hour", default="peak")
    parser.add_argument("--scenario", choices=tuple(tech.SCENARIOS), default="assigned_mix")
    parser.add_argument("--input-dir", type=tech.Path, default=tech.OUTPUT)
    parser.add_argument("--output-dir", type=tech.Path, default=tech.OUTPUT)
    args = parser.parse_args()
    try:
        model = tech.load_model(args.k_pools, args.synthetic_count, args.input_dir)
        run = tech.run_balancing(model, args.hour, args.scenario)
        stem = f"technology_{model['tag']}_{tech.experiment_suffix(run['hour'], args.scenario)}"
        a, p, m = (args.output_dir/f"{stem}_{suffix}.csv" for suffix in ("assignments", "pools", "parameters"))
        rows, pools = tech.assignment_rows(model, run), tech.pool_rows(model, run)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        tech.balance.write_csv(a, rows)
        tech.balance.write_csv(p, pools)
        parameters = tech.parameter_record(model, run, args.hour, dict(model=model["paths"]["model"], assignments=a, pools=p))
        tech.balance.write_csv(m, [parameters])
    except (OSError, ValueError, RuntimeError, OverflowError, csv.Error) as error:
        parser.error(str(error))
    print(f"RRHs: {len(rows)} | Pools: {len(pools)} | Analysis hour: {run['hour']:.6g}")
    for method in ("count", "load"):
        print(f"{method}: changed={sum(row[f'{method}_changed'] for row in rows)}")
    for path in (a, p, m):
        print(path)


if __name__ == "__main__":
    main()
