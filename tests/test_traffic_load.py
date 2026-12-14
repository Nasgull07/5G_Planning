import argparse
import csv
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_traffic_load.py"
spec = importlib.util.spec_from_file_location("traffic_load", SCRIPT)
load = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load)


class TrafficLoadTests(unittest.TestCase):
    def rrhs(self):
        return {
            "r": dict(traffic_category="Residential", best_feasible_bbu_pool="A"),
            "o": dict(traffic_category="Office", best_feasible_bbu_pool="B"),
            "m": dict(traffic_category="Mixed", best_feasible_bbu_pool=""),
        }

    def test_mixed_normalization_and_weight_endpoints(self):
        profiles = load.make_profiles([2, 0], [0, 4], .5)
        self.assertEqual(profiles["Residential"], [1, 0])
        self.assertEqual(profiles["Office"], [0, 1])
        self.assertEqual(profiles["Mixed"], [1, 1])
        self.assertEqual(load.make_profiles([2, 1], [1, 3], 1)["Mixed"], [1, .5])
        self.assertEqual(load.make_profiles([2, 1], [1, 3], 0)["Mixed"], [1/3, 1])
        for rw in (-.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                load.make_profiles([1, 0], [0, 1], rw)
        for residential in ([0, 0], [-1, 1], [math.inf, 1]):
            with self.assertRaises(ValueError):
                load.make_profiles(residential, [1, 2], .5)

    def test_conservation_counterfactuals_unserved_and_empty_pool(self):
        profiles = load.make_profiles([1, 0], [0, 1], .5)
        peaks = dict(zip(load.CATEGORIES, (10, 20, 30)))
        result, counts = load.aggregate_load(self.rrhs(), ["A", "B", "C"], profiles, peaks)
        actual = result["assigned_mix"]
        self.assertEqual(actual["served"], [10, 20])
        self.assertEqual(actual["unserved"], [30, 30])
        self.assertEqual(actual["offered"], [40, 50])
        self.assertEqual(actual["pools"]["C"], [0, 0])
        self.assertEqual(result["all_residential"]["offered"], [30, 0])
        self.assertEqual(result["all_office"]["offered"], [0, 60])
        rows = list(load.csv_records([0, 12], result, counts))
        self.assertEqual(len(rows), 3*2*4)
        for scenario in load.SCENARIOS:
            for i, hour in enumerate((0, 12)):
                snapshot = [r for r in rows if r["scenario"] == scenario and r["time_hour"] == hour]
                self.assertEqual(sum(r["rrh_count"] for r in snapshot), 3)
                self.assertEqual(sum(r["load_mbph"] for r in snapshot), result[scenario]["offered"][i])
        doubled, _ = load.aggregate_load(self.rrhs(), ["A", "B", "C"], profiles,
                                         {c: 2*v for c, v in peaks.items()})
        self.assertEqual(doubled["assigned_mix"]["offered"], [80, 100])
        for invalid in ((0, 0, 0), (-1, 1, 1), (math.nan, 1, 1)):
            with self.assertRaises(ValueError):
                load.aggregate_load(self.rrhs(), ["A", "B", "C"], profiles, dict(zip(load.CATEGORIES, invalid)))

    def test_coordinate_join_renumbered_ids_and_scenario_rejection(self):
        summaries = [dict(rrh_id="RRH_001", latitude="41.1", longitude="2.1", is_synthetic="False")]
        traffic = [dict(rrh_id='["site-original"]', latitude="41.10000000", longitude="2.10000000",
                        is_synthetic="False", traffic_category="Mixed")]
        rrhs = load.match_traffic(summaries, traffic, 0)
        self.assertEqual(rrhs["RRH_001"]["traffic_category"], "Mixed")
        self.assertEqual(rrhs["RRH_001"]["traffic_rrh_id"], '["site-original"]')
        for altered in (dict(traffic[0], latitude="41.2"), dict(traffic[0], is_synthetic="True")):
            with self.assertRaises(ValueError):
                load.match_traffic(summaries, [altered], 0)
        with self.assertRaises(ValueError):
            load.match_traffic(summaries, traffic * 2, 0)

    def test_delay_links_must_be_complete_and_assignment_viable(self):
        rrhs = {"r": dict(best_feasible_bbu_pool="A", service_status="served",
                          feasible_pool_count="1", feasible_pools="A")}
        links = [dict(rrh_id="r", bbu_pool="A", rtt_us="10", is_feasible="True", is_best_feasible="True"),
                 dict(rrh_id="r", bbu_pool="B", rtt_us="50", is_feasible="False", is_best_feasible="False")]
        self.assertEqual(load.validate_links(rrhs, links, 2), ["A", "B"])
        with self.assertRaises(ValueError):
            load.validate_links(rrhs, links[:-1], 2)
        rrhs["r"]["best_feasible_bbu_pool"] = "B"
        with self.assertRaises(ValueError):
            load.validate_links(rrhs, links, 2)

    def test_profiles_and_standalone_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.csv"
            fields = ["t_day", "thp_mon_xu17_residential", "thp_mon_xu17_office"]
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle); writer.writerow(fields)
                for i in range(144):
                    writer.writerow([i/144, 1+i/144, 2-i/144])
            hours, profiles, columns = load.load_profiles(path, "mon", .5)
            self.assertEqual(len(hours), 144)
            self.assertEqual(hours[48], 8)
            peaks = dict(zip(load.CATEGORIES, (10, 20, 30)))
            rrhs = self.rrhs()
            result, counts = load.aggregate_load(rrhs, ["A", "B", "C"], profiles, peaks)
            args = argparse.Namespace(k_pools=3, synthetic_count=0, rw=.5)
            page = load.build_report(hours, profiles, peaks, result, counts, rrhs,
                                     ["A", "B", "C"], args, [path], columns)
            self.assertEqual(page.count("<svg"), 6)
            self.assertIn('<html lang="en">', page)
            self.assertIn("Assumed peaks", page)
            self.assertIn("Served / unserved RRHs", page)
            self.assertNotIn('<script', page)
            self.assertIn("scope", list(load.csv_records(hours, result, counts))[0])
            with self.assertRaises(ValueError):
                load.load_profiles(path, "tue", .5)
            rows = path.read_text().splitlines()
            path.write_text("\n".join(rows[:-1]) + "\n")
            with self.assertRaises(ValueError):
                load.load_profiles(path, "mon", .5)


if __name__ == "__main__":
    unittest.main()
