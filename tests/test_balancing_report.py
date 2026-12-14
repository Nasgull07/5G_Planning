import argparse
import math
from pathlib import Path
import tempfile
import unittest

from scripts import balance_rrh_assignment as balance
from scripts import generate_balancing_report as report


def experiment_fixture(root):
    delay_dir, directory = root/"output/delay", root/"output/balancing"
    delay_dir.mkdir(parents=True)
    directory.mkdir(parents=True)
    processed, inputs_dir = root/"data/processed", root/"data/input"
    processed.mkdir(parents=True)
    inputs_dir.mkdir(parents=True)
    specification = {"fixed": {"A": 0}, "office": {"A": 1, "B": 2},
                     "mixed": {"A": .5, "B": 1.5}, "unserved": {}}
    categories = dict(fixed="Residential", office="Office", mixed="Mixed", unserved="Residential")
    rrhs, raw_links, traffic = {}, [], []
    pools = ["A", "B", "C"]
    for i, (identifier, options) in enumerate(specification.items()):
        rrhs[identifier] = dict(rrh_id=identifier, latitude=41+i*.01, longitude=2,
            is_synthetic=False, service_status="served" if options else "unserved",
            best_feasible_bbu_pool="A" if options else "", feasible_pool_count=len(options),
            feasible_pools=";".join(options))
        traffic.append(dict(rrh_id=f"source_{identifier}", latitude=41+i*.01, longitude=2,
                            is_synthetic=False, traffic_category=categories[identifier]))
        for pool in pools:
            distance = options.get(pool, 30)
            raw_links.append(dict(rrh_id=identifier, bbu_pool=pool, distance_km=distance,
                rtt_us=distance*10, is_feasible=pool in options, is_best_feasible=pool == "A" and bool(options)))
    summary_path, links_path = delay_dir/"rrh_delay_k3_summary.csv", delay_dir/"rrh_pool_k3_links.csv"
    traffic_path, profiles_path = processed/"scenario_sites_traffic_random.csv", inputs_dir/"traffic.csv"
    balance.write_csv(summary_path, list(rrhs.values()))
    balance.write_csv(links_path, raw_links)
    balance.write_csv(traffic_path, traffic)
    balance.write_csv(profiles_path, [dict(t_day=i/144, thp_mon_xu17_residential=1+i/144,
                                           thp_mon_xu17_office=2-i/144) for i in range(144)])
    links = {(row["rrh_id"], row["bbu_pool"]): row for row in raw_links}
    args = argparse.Namespace(method="load", k_pools=3, synthetic_count=0, rpm=10, opm=20, xpm=30,
        rw=.5, day="mon", hour="8", scenario="assigned_mix", traffic=traffic_path, profiles=profiles_path)
    loads, effective, hour, columns = balance.prepare_loads(rrhs, pools, args)
    for method in ("count", "load"):
        assigned, stages, orders = (balance.balance_by_count(rrhs, pools, links) if method == "count" else
                                    balance.balance_by_load(rrhs, pools, links, loads))
        details, summaries = balance.result_tables(rrhs, pools, links, assigned, stages, orders)
        suffix = "count" if method == "count" else "load_h0800"
        if method == "load":
            balance.add_load_results(details, summaries, rrhs, loads, effective)
            parameters = balance.load_parameters(args, hour, columns, details,
                dict(summary=summary_path, links=links_path, traffic=traffic_path, profiles=profiles_path))
            balance.write_csv(directory/"balance_k3_load_h0800_parameters.csv", [parameters])
        balance.write_csv(directory/f"rrh_balance_k3_{suffix}_assignments.csv", details)
        balance.write_csv(directory/f"bbu_balance_k3_{suffix}_summary.csv", summaries)
    return directory


class BalancingReportTests(unittest.TestCase):
    def test_comparison_metrics_daily_conservation_and_offline_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = experiment_fixture(root)
            experiment = report.load_experiment(3, 0, "8", "assigned_mix", directory, root)
            metrics, counts, loads = report.method_metrics(experiment)
            for method in report.METHODS:
                self.assertEqual(metrics[method]["served"], 3)
                self.assertEqual(metrics[method]["unserved"], 1)
                self.assertEqual(counts[method]["C"], 0)
                self.assertAlmostEqual(metrics[method]["load_mean"], metrics["delay"]["load_mean"])
                for actual, expected in zip(experiment["daily"][method]["offered"], experiment["daily"]["delay"]["offered"]):
                    self.assertAlmostEqual(actual, expected)
            self.assertEqual(metrics["count"]["changed"], 1)
            self.assertLess(metrics["load"]["load_cv"], metrics["delay"]["load_cv"])
            page, _ = report.build_report(experiment, 1)
            self.assertEqual(page.count("<svg"), 5)
            self.assertIn('<html lang="en">', page)
            self.assertIn("Mean processing requirement", page)
            self.assertIn("not an hourly reassignment simulation", page)
            self.assertIn("Unserved", page)
            self.assertNotIn("<script", page)

    def test_distance_histogram_boundaries_include_zero_and_final_endpoint(self):
        labels, bins = report.distance_histograms({"delay": dict(distances=[0, .5, 1, 2])}, 1)
        self.assertEqual(labels, ["[0, 1)", "[1, 2]"])
        self.assertEqual(bins["delay"], [2, 2])
        for width in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                report.distance_histograms({"delay": dict(distances=[])}, width)

    def test_changed_source_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = experiment_fixture(root)
            path = root/"data/input/traffic.csv"
            path.write_text(path.read_text()+"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                report.load_experiment(3, 0, "8", "assigned_mix", directory, root)

    def test_changed_load_or_pool_summary_is_rejected(self):
        for kind in ("load", "summary"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                directory = experiment_fixture(root)
                path = directory/("rrh_balance_k3_load_h0800_assignments.csv" if kind == "load"
                                  else "bbu_balance_k3_count_summary.csv")
                rows = balance.read_csv(path, set())
                rows[0]["load_mbph" if kind == "load" else "balanced_rrh_count"] = "9999"
                balance.write_csv(path, rows)
                with self.assertRaises(ValueError):
                    report.load_experiment(3, 0, "8", "assigned_mix", directory, root)

    def test_missing_experiment_or_count_results_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = experiment_fixture(root)
            with self.assertRaises(FileNotFoundError):
                report.load_experiment(3, 0, "peak", "assigned_mix", directory, root)
            (directory/"rrh_balance_k3_count_assignments.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                report.load_experiment(3, 0, "8", "assigned_mix", directory, root)


if __name__ == "__main__":
    unittest.main()
