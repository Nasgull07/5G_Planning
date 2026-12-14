#!/usr/bin/env python3
"""Prepare the independent technology-capacity / mean-weekday experiment."""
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
    for key, default in (("rw", .5), ("ru", 1.), ("ou", 1.), ("xu", 1.)):
        parser.add_argument(f"--{key}", type=float, default=default)
    parser.add_argument("--traffic", type=tech.Path, default=tech.ROOT/"data/processed/scenario_sites_traffic_random.csv")
    parser.add_argument("--profiles", type=tech.Path, default=tech.ROOT/"data/input/traffic.csv")
    parser.add_argument("--output-dir", type=tech.Path, default=tech.OUTPUT)
    args = parser.parse_args()
    try:
        paths = tech.prepare_model(args.k_pools, args.synthetic_count, args.traffic, args.profiles,
                                  args.output_dir, args.rw, args.ru, args.ou, args.xu)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print("Mean Monday-Friday profiles; Mixed is not renormalized; synthetic capacities are 4G.")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
