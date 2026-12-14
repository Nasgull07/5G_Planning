import argparse
import math
from pathlib import Path
import tempfile
import unittest

from scripts import balance_rrh_assignment as balance


def fixture(specification, pools=("A", "B", "C")):
    rrhs, links = {}, []
    for i, (identifier, feasible) in enumerate(specification.items()):
        best = min(feasible, key=lambda p: (feasible[p], p)) if feasible else ""
        rrhs[identifier] = dict(
            rrh_id=identifier, latitude=str(41+i*.001), longitude="2", is_synthetic="False",
            best_feasible_bbu_pool=best, service_status="served" if feasible else "unserved",
            feasible_pool_count=str(len(feasible)), feasible_pools=";".join(sorted(feasible)))
        for pool in pools:
            distance = feasible.get(pool, 100)
            links.append(dict(rrh_id=identifier, bbu_pool=pool, distance_km=distance,
                              rtt_us=distance*10, is_feasible=pool in feasible,
                              is_best_feasible=pool == best))
    return rrhs, links


class CountBalancingTests(unittest.TestCase):
    def test_fixed_first_then_fewest_options_and_count_updates(self):
        rrhs, raw = fixture({"flex_three": {"A": .1, "B": .2, "C": .3},
                            "flex_two": {"A": 1, "B": 2}, "flex_one": {"A": 1, "B": 2},
                            "forced2": {"A": 1}, "forced1": {"A": 1}, "unserved": {}})
        pools = balance.validate_links(rrhs, raw, 3)
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        assigned, stages, orders = balance.balance_by_count(rrhs, pools, links)
        self.assertEqual(assigned, {"forced1": "A", "forced2": "A", "flex_one": "B",
                                    "flex_two": "B", "flex_three": "C", "unserved": ""})
        self.assertLess(orders["forced2"], orders["flex_one"])
        self.assertLess(orders["flex_two"], orders["flex_three"])
        self.assertEqual(stages["unserved"], "unserved")
        self.assertEqual(orders["unserved"], "")
        details, summary = balance.result_tables(rrhs, pools, links, assigned, stages, orders)
        self.assertEqual([r["balanced_rrh_count"] for r in summary], [2, 2, 1])
        self.assertEqual(sum(r["changed_assignment"] for r in details), 3)
        self.assertEqual(sum(r["incoming_rrh_count"] for r in summary), 3)
        self.assertEqual(sum(r["outgoing_rrh_count"] for r in summary), 3)
        self.assertEqual(sum(r["fixed_rrh_count"] for r in summary), 2)
        self.assertEqual(sum(r["delta_rrh_count"] for r in summary), 0)

    def test_ties_use_distance_then_pool_id_and_are_reproducible(self):
        rrhs, raw = fixture({"r": {"A": 2, "B": 1}})
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        self.assertEqual(balance.balance_by_count(rrhs, ["C", "B", "A"], links)[0]["r"], "B")
        rrhs, raw = fixture({"b": {"A": 1, "B": 1}, "a": {"A": 1, "B": 1}})
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        assigned, _, orders = balance.balance_by_count(rrhs, ["B", "A", "C"], links)
        self.assertEqual(assigned, {"a": "A", "b": "B"})
        self.assertLess(orders["a"], orders["b"])
        self.assertEqual(balance.balance_by_count(dict(reversed(list(rrhs.items()))),
                                                  ["C", "A", "B"], links)[0], assigned)

    def test_unserved_and_empty_pools_are_preserved(self):
        rrhs, raw = fixture({"r": {}})
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        assignments, stages, orders = balance.balance_by_count(rrhs, ["A", "B", "C"], links)
        details, summary = balance.result_tables(rrhs, ["A", "B", "C"], links, assignments, stages, orders)
        self.assertEqual(details[0]["balanced_distance_km"], "")
        self.assertFalse(details[0]["changed_assignment"])
        self.assertTrue(all(r["balanced_rrh_count"] == 0 for r in summary))

    def test_loading_resolution_and_rejecting_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                balance.input_paths(3, 0, root)
            rrhs, raw = fixture({"r": {"A": 1}})
            output = root / "output/delay"
            output.mkdir(parents=True)
            a = output / "rrh_delay_k3_summary.csv"
            b = output / "rrh_pool_k3_links.csv"
            balance.write_csv(a, list(rrhs.values()))
            balance.write_csv(b, raw)
            self.assertEqual(balance.input_paths(3, 0, root), (a, b, "k3"))
            loaded, pools, links = balance.load_inputs(a, b, 3, 0)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(links), 3)
            with self.assertRaisesRegex(ValueError, "S does not match"):
                balance.load_inputs(a, b, 3, 1)
            balance.write_csv(b, raw[:-1])
            with self.assertRaises(ValueError):
                balance.load_inputs(a, b, 3, 0)
            raw[0]["distance_km"] = "nan"
            balance.write_csv(b, raw)
            with self.assertRaises(ValueError):
                balance.load_inputs(a, b, 3, 0)


class LoadBalancingTests(unittest.TestCase):
    def test_load_criterion_differs_from_count_and_updates_after_each_rrh(self):
        rrhs, raw = fixture({"forced_a": {"A": 1}, "forced_b": {"B": 1},
                            "a_light": {"A": 1, "B": 2}, "z_heavy": {"A": 1, "B": 2}})
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        loads = {"forced_a": 9, "forced_b": 1, "a_light": 1, "z_heavy": 8}
        assigned, stages, orders = balance.balance_by_load(rrhs, ["A", "B", "C"], links, loads)
        self.assertEqual(assigned["forced_a"], "A")
        self.assertEqual(assigned["forced_b"], "B")
        self.assertEqual(assigned["z_heavy"], "B")
        self.assertEqual(assigned["a_light"], "A")
        self.assertLess(orders["z_heavy"], orders["a_light"])
        self.assertEqual(stages["z_heavy"], "load")
        details, summary = balance.result_tables(rrhs, ["A", "B", "C"], links, assigned, stages, orders)
        for identifier, row in rrhs.items():
            row.update(traffic_category="Mixed", traffic_rrh_id=identifier)
        balance.add_load_results(details, summary, rrhs, loads, {r: "Mixed" for r in rrhs})
        self.assertEqual([r["balanced_load_mbph"] for r in summary], [10, 9, 0])
        self.assertEqual([r["delay_load_mbph"] for r in summary], [18, 1, 0])
        self.assertEqual(sum(r["flexible_rrh_count"] for r in summary), 2)
        self.assertEqual(sum(r["delta_load_mbph"] for r in summary), 0)
        scaled = {r: w*1000 for r, w in loads.items()}
        self.assertEqual(balance.balance_by_load(rrhs, ["C", "B", "A"], links, scaled)[0], assigned)

    def test_fewest_options_has_priority_over_larger_load(self):
        rrhs, raw = fixture({"many": {"A": 1, "B": 2, "C": 3}, "few": {"A": 1, "B": 2}})
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        assigned, _, orders = balance.balance_by_load(rrhs, ["A", "B", "C"], links, {"many": 100, "few": 1})
        self.assertLess(orders["few"], orders["many"])
        self.assertEqual(assigned["few"], "A")
        self.assertEqual(assigned["many"], "B")

    def test_unserved_zero_load_and_invalid_loads(self):
        rrhs, raw = fixture({"r": {"A": 1, "B": 1}, "unserved": {}})
        links = {(r["rrh_id"], r["bbu_pool"]): r for r in raw}
        assigned, _, _ = balance.balance_by_load(rrhs, ["A", "B", "C"], links, {"r": 0, "unserved": 100})
        self.assertEqual(assigned, {"r": "A", "unserved": ""})
        for loads in ({"r": 1}, {"r": -1, "unserved": 1}, {"r": math.nan, "unserved": 1}):
            with self.assertRaises(ValueError):
                balance.balance_by_load(rrhs, ["A", "B", "C"], links, loads)

    def test_hour_selection_and_tags(self):
        hours = [0, 8, 15, 21]
        self.assertEqual(balance.select_time("peak", hours, [0, 3, 3, 1]), 1)
        self.assertEqual(balance.select_time("15", hours, [0, 3, 3, 1]), 2)
        self.assertEqual(balance.hour_tag(13+50/60), "h1350")
        self.assertEqual(balance.hour_tag(8), "h0800")
        for hour in ("-1", "24", "nan", "8.1", "invalid"):
            with self.assertRaises(ValueError):
                balance.select_time(hour, hours, [0, 3, 3, 1])

    def test_profile_loading_and_scenarios_use_same_model_as_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rrhs, raw = fixture({"r": {"A": 1}})
            traffic = [dict(rrh_id="source_r", latitude=rrhs["r"]["latitude"], longitude="2",
                            is_synthetic="False", traffic_category="Residential")]
            traffic_path, profiles_path = root/"traffic.csv", root/"profiles.csv"
            balance.write_csv(traffic_path, traffic)
            balance.write_csv(profiles_path, [dict(t_day=i/144, thp_mon_xu17_residential=1+i/144,
                                                  thp_mon_xu17_office=2-i/144) for i in range(144)])
            args = argparse.Namespace(rpm=10, opm=20, xpm=30, traffic=traffic_path,
                profiles=profiles_path, synthetic_count=0, day="mon", rw=.5, hour="8", scenario="assigned_mix")
            loads, categories, hour, columns = balance.prepare_loads(rrhs, ["A", "B", "C"], args)
            hours, profiles, _ = balance.load_profiles(profiles_path, "mon", .5)
            self.assertEqual(loads["r"], 10*profiles["Residential"][hours.index(8)])
            self.assertEqual(categories, {"r": "Residential"})
            self.assertEqual(hour, 8)
            args.scenario = "all_office"
            loads, categories, _, _ = balance.prepare_loads(rrhs, ["A", "B", "C"], args)
            self.assertEqual(loads["r"], 20*profiles["Office"][hours.index(8)])
            self.assertEqual(categories, {"r": "Office"})
            args.rpm = None
            with self.assertRaises(ValueError):
                balance.prepare_loads(rrhs, ["A", "B", "C"], args)


if __name__ == "__main__":
    unittest.main()
