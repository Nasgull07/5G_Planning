"""Run a plan from its config and keep everything it produced in its own folder.

    python -m planner.runs runs/<folder>

The folder only needs a config.json. Equal configs give equal results.
"""

import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from .metrics import describe
from .placement import METHODS, Infeasible, solve
from .scenario import add_traffic, build_scenario, demand_gb, project

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DEFAULTS = {
    "scenario": {"real": 400, "synthetic": 100, "min_distance_m": 200.0, "seed": 42},
    "traffic": {"mode": "data", "office_threshold": 5, "percentages": [50, 20, 30], "seed": 42},
    "planning": {
        "pool_counts": [25, 30, 35, 40, 45],
        "methods": list(METHODS),
        "limits_km": [2.0, 5.0],
        "balance_weight": 150.0,
    },
}
TABLES = ("summary", "pools", "assignments", "sites")
# shortcut: a run is called dead after this silence, raise it if scenarios grow well past 500 RRHs
STALE_SECONDS = 300


def validate(config):
    planning = config["planning"]
    total = config["scenario"]["real"] + config["scenario"]["synthetic"]
    if not planning["pool_counts"] or not planning["methods"]:
        raise ValueError("Choose at least one K and one method.")
    if any(not 1 <= k <= total for k in planning["pool_counts"]):
        raise ValueError(f"K must be between 1 and the number of RRHs ({total}).")
    if set(planning["methods"]) - set(METHODS):
        raise ValueError("Unknown method.")
    if len(planning["limits_km"]) != 2 or min(planning["limits_km"]) <= 0 or planning["balance_weight"] <= 0:
        raise ValueError("Distance limits and balance weight must be greater than 0.")


def _write(path, text):
    """Replace a file in one step; OneDrive or the app may hold it open for a moment."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    for attempt in range(20):
        try:
            return os.replace(temporary, path)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)


def create(config, name=""):
    validate(config)
    slug = re.sub(r"[^\w-]+", "-", name.strip()).strip("-")[:40]
    folder = RUNS / (datetime.now().strftime("%Y%m%d-%H%M%S") + (f"_{slug}" if slug else ""))
    folder.mkdir(parents=True)
    _write(folder / "config.json", json.dumps(config, indent=2, ensure_ascii=False))
    set_status(folder, "running", 0.0, "Preparing")
    return folder


def start(folder):
    """Launch the run as a separate process, so the interface stays responsive."""
    with (folder / "log.txt").open("w", encoding="utf-8") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "planner.runs", str(folder)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def set_status(folder, state, progress, message, skipped=()):
    status = {"state": state, "progress": progress, "message": message, "skipped": list(skipped)}
    _write(folder / "status.json", json.dumps(status, ensure_ascii=False))


def status(folder):
    path = folder / "status.json"
    if not path.is_file():
        return {"state": "failed", "progress": 0.0, "message": "No status", "skipped": []}
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["state"] == "running" and time.time() - path.stat().st_mtime > STALE_SECONDS:
        result.update(state="failed", message="The run was interrupted.")
    return result


def folders():
    """Every run, newest first."""
    return sorted((path.parent for path in RUNS.glob("*/config.json")), reverse=True)


def load_config(folder):
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))


def load(folder):
    return {name: pd.read_csv(folder / f"{name}.csv") for name in TABLES}


def execute(folder):
    config = load_config(folder)
    validate(config)
    planning = config["planning"]
    sites = add_traffic(build_scenario(**config["scenario"]), **config["traffic"])
    demand = demand_gb(sites)
    peak_load = demand[:, demand.sum(axis=0).argmax()]

    results, skipped = [], []
    pool_counts = sorted(set(planning["pool_counts"]))
    total = len(pool_counts) * len(planning["methods"])
    for index, k in enumerate(pool_counts):
        solved = 0

        def on_step(message):
            done = index * len(planning["methods"]) + solved
            set_status(folder, "running", done / total, message, skipped)

        try:
            for method, pools, assigned in solve(
                project(sites), sites["zone"].to_numpy(), planning["limits_km"], peak_load,
                sites["rrh_id"], k, planning["methods"], planning["balance_weight"], on_step,
            ):
                results.append(describe(sites, demand, planning["limits_km"], k, method, pools, assigned))
                solved += 1
                print(f"K={k} {method}: ok", flush=True)
        except Infeasible as error:
            skipped.append(str(error))
            print(error, flush=True)
    if not results:
        raise Infeasible(" ".join(skipped))

    summary, pools, assignments = zip(*results)
    tables = (pd.DataFrame(summary), pd.concat(pools), pd.concat(assignments), sites)
    for name, table in zip(TABLES, tables):
        table.to_csv(folder / f"{name}.csv", index=False)
    set_status(folder, "done", 1.0, "Done", skipped)


def main():
    folder = Path(sys.argv[1]).resolve()
    try:
        execute(folder)
    except Exception as error:
        traceback.print_exc()
        set_status(folder, "failed", 0.0, str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
