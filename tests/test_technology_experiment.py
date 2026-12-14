import csv
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import technology_traffic as tech
from scripts import generate_technology_report as report


def fixture(root):
    d, p, i = root/"output/delay", root/"data/processed", root/"data/input"
    for directory in (d, p, i):
        directory.mkdir(parents=True)
    rrhs, traffic, links = [], [], []
    options = {"fixed": {"A": 0}, "office": {"A": 1, "B": 2},
               "mixed": {"A": .5, "B": 1.5}, "unserved": {}}
    for n, (identifier, eligible) in enumerate(options.items()):
        synthetic = identifier == "mixed"
        rrhs.append(dict(rrh_id=identifier, latitude=41+n*.01, longitude=2, is_synthetic=synthetic,
            best_feasible_bbu_pool="A" if eligible else "", service_status="served" if eligible else "unserved",
            feasible_pool_count=len(eligible), feasible_pools=";".join(eligible)))
        traffic.append(dict(rrh_id=f"source_{identifier}", latitude=41+n*.01, longitude=2,
            is_synthetic=synthetic, technology="5G" if identifier in {"office", "mixed"} else "4G",
            traffic_category="Office" if identifier == "office" else "Mixed" if synthetic else "Residential"))
        for pool in ("A", "B", "C"):
            distance = eligible.get(pool, 30)
            links.append(dict(rrh_id=identifier, bbu_pool=pool, distance_km=distance, rtt_us=distance*10,
                is_feasible=pool in eligible, is_best_feasible=pool == "A" and bool(eligible)))
    summary, link_path = d/"rrh_delay_k3_s1_summary.csv", d/"rrh_pool_k3_s1_links.csv"
    traffic_path, profiles_path = p/"scenario_sites_traffic_random.csv", i/"traffic.csv"
    for path, rows in ((summary, rrhs), (link_path, links), (traffic_path, traffic)):
        tech.balance.write_csv(path, rows)
    rows = []
    for sample in range(144):
        row = dict(t_day=sample/144)
        for day, weekday in enumerate(tech.WEEKDAYS):
            row[f"thp_{weekday}_xu17_residential"] = .2+.1*day+.1*sample/144
            row[f"thp_{weekday}_xu17_office"] = .8-.1*day-.1*sample/144
        rows.append(row)
    tech.balance.write_csv(profiles_path, rows)
    return traffic_path, profiles_path, [summary, link_path, traffic_path, profiles_path]


def save_run(model, directory, requested_hour="8", scenario="assigned_mix"):
    run = tech.run_balancing(model, requested_hour, scenario)
    stem = f"technology_{model['tag']}_{tech.experiment_suffix(run['hour'], scenario)}"
    a, p, m = [directory/f"{stem}_{suffix}.csv" for suffix in ("assignments", "pools", "parameters")]
    tech.balance.write_csv(a, tech.assignment_rows(model, run))
    tech.balance.write_csv(p, tech.pool_rows(model, run))
    parameters = tech.parameter_record(model, run, requested_hour, dict(model=model["paths"]["model"], assignments=a, pools=p))
    tech.balance.write_csv(m, [parameters])
    return run, a, p, m


class TechnologyExperimentTests(unittest.TestCase):
    def test_exact_capacity_formulas_and_synthetic_policy(self):
        rates, overhead = tech.capacities()
        self.assertAlmostEqual(rates["4G"], 146.03084112)
        self.assertAlmostEqual(rates["5G"], 1752.75009)
        self.assertAlmostEqual(rates["4G"]*450, 65713.878504)
        self.assertAlmostEqual(rates["5G"]*450, 788737.5405)
        self.assertAlmostEqual(overhead, .2175714285714286)
        self.assertEqual(tech.capacity_technology("5G", "True"), "4G")
        self.assertEqual(tech.capacity_technology("5G", "False"), "5G")
        with self.assertRaises(ValueError):
            tech.capacity_technology("unknown", "False")

    def test_weekday_average_and_mixed_are_not_renormalized(self):
        with tempfile.TemporaryDirectory() as temporary:
            traffic, profiles_path, _ = fixture(Path(temporary))
            hours, profiles = tech.weekday_profiles(profiles_path, .5)
            self.assertEqual(len(hours), 144)
            self.assertAlmostEqual(profiles["Residential"][0], .4)
            self.assertAlmostEqual(profiles["Office"][0], .6)
            self.assertTrue(all(math.isclose(v, .5) for v in profiles["Mixed"]))
            self.assertLess(max(profiles["Residential"]), 1)
            self.assertLess(max(profiles["Mixed"]), 1)
            with self.assertRaises(ValueError):
                tech.weekday_profiles(profiles_path, 1.1)

    def test_preparation_preserves_inputs_and_uses_capacity_per_rrh(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            traffic, profiles, inputs = fixture(root)
            before = {p: p.read_bytes() for p in inputs}
            output = root/"output/technology_experiment"
            tech.prepare_model(3, 1, traffic, profiles, output, root=root)
            model = tech.load_model(3, 1, output, root)
            self.assertEqual(model["rrhs"]["office"]["capacity_technology"], "5G")
            self.assertEqual(model["rrhs"]["mixed"]["source_technology"], "5G")
            self.assertEqual(model["rrhs"]["mixed"]["capacity_technology"], "4G")
            loads = tech.demand_at(model, 0, "all_residential")
            self.assertAlmostEqual(loads["office"]/loads["fixed"], tech.capacities()[0]["5G"]/tech.capacities()[0]["4G"])
            for path in inputs:
                self.assertEqual(path.read_bytes(), before[path])

    def test_balancing_report_and_24h_conservation_without_rerunning_algorithms(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            traffic, profiles, inputs = fixture(root)
            directory = root/"output/technology_experiment"
            tech.prepare_model(3, 1, traffic, profiles, directory, root=root)
            model = tech.load_model(3, 1, directory, root)
            run, _, _, _ = save_run(model, directory)
            for method, assigned in run["assignments"].items():
                self.assertEqual(assigned["fixed"], "A")
                self.assertEqual(assigned["unserved"], "")
                for a, b in zip(run["daily"]["delay"]["offered"], run["daily"][method]["offered"]):
                    self.assertAlmostEqual(a, b)
            with patch.object(tech.balance, "balance_by_count", side_effect=AssertionError("must not rerun")), \
                    patch.object(tech.balance, "balance_by_load", side_effect=AssertionError("must not rerun")):
                experiment = report.load_experiment(3, 1, "8", "assigned_mix", directory, root)
                page, metrics = report.report_html(experiment)
            self.assertEqual(page.count("<svg"), 11)
            self.assertIn("no renormalization", page)
            self.assertIn("Synthetic RRHs use LTE capacity", page)
            self.assertNotIn("<script", page)
            for method in metrics:
                self.assertEqual(metrics[method]["served"], 3)
                self.assertEqual(metrics[method]["unserved"], 1)
                self.assertAlmostEqual(metrics[method]["load_mean"], metrics["delay"]["load_mean"])

    def test_changed_input_or_prepared_profile_rejected(self):
        for label in ("source", "prepared"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                traffic, profiles, _ = fixture(root)
                directory = root/"output/technology_experiment"
                rrhs_path, prepared, model_path = tech.prepare_model(3, 1, traffic, profiles, directory, root=root)
                path = profiles if label == "source" else prepared
                path.write_text(path.read_text()+"\n")
                with self.assertRaisesRegex(ValueError, "Missing or changed"):
                    tech.load_model(3, 1, directory, root)

    def test_peak_uses_capacity_weighted_network_demand(self):
        rrhs = {"r": dict(traffic_category="Residential", phy_capacity_max_mbph=1, best_feasible_bbu_pool="A"),
                "o": dict(traffic_category="Office", phy_capacity_max_mbph=100, best_feasible_bbu_pool="A")}
        model = dict(rrhs=rrhs, pools=["A"], links={(i, "A"): dict(is_feasible=True, distance_km=0) for i in rrhs},
                     utilization=dict.fromkeys(tech.CATEGORIES, 1), hours=[0, 1],
                     profiles=dict(Residential=[1, 0], Office=[0, 1], Mixed=[.5, .5]))
        run = tech.run_balancing(model)
        self.assertEqual(run["hour"], 1)
        self.assertEqual(run["loads"], {"r": 0, "o": 100})

    def test_invalid_schedule_not_repaired_and_invalid_utilization_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            traffic, path, _ = fixture(Path(temporary))
            rows = tech.balance.read_csv(path, {"t_day"})
            rows[0]["t_day"] = "en"
            tech.balance.write_csv(path, rows)
            with self.assertRaises(ValueError):
                tech.weekday_profiles(path, .5)
        for settings in ((.5, 0, 0, 0), (.5, 2, 1, 1), (math.nan, 1, 1, 1)):
            with self.assertRaises(ValueError):
                tech.validate_settings(*settings)

    def test_tampered_assignment_rejected_even_if_fingerprint_updated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            traffic, profiles, _ = fixture(root)
            directory = root/"output/technology_experiment"
            tech.prepare_model(3, 1, traffic, profiles, directory, root=root)
            model = tech.load_model(3, 1, directory, root)
            _, a, p, m = save_run(model, directory)
            rows = tech.balance.read_csv(a, {"rrh_id"})
            rows[0]["load_bbu_pool"] = "C"
            tech.balance.write_csv(a, rows)
            params = tech.balance.read_csv(m, {"model"})
            params[0]["assignments_sha256"] = tech.fingerprint(a)
            tech.balance.write_csv(m, params)
            with self.assertRaises(ValueError):
                report.load_experiment(3, 1, "8", "assigned_mix", directory, root)


if __name__ == "__main__":
    unittest.main()
