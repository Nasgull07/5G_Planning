"""python -m unittest"""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from planner import runs
from planner.metrics import cv_through_day, describe
from planner.placement import METHODS, Infeasible, assign_by_multiplexing, solve, zone_quotas
from planner.scenario import add_traffic, build_scenario, classify_zones, demand_gb, project

LIMITS = [2.0, 5.0]


class ScenarioTests(unittest.TestCase):
    def test_same_seed_same_scenario_and_spacing_is_respected(self):
        sites = build_scenario(real=60, synthetic=40, min_distance_m=300, seed=7)
        self.assertTrue(sites.equals(build_scenario(real=60, synthetic=40, min_distance_m=300, seed=7)))
        self.assertTrue(sites["rrh_id"].is_unique)
        xy = project(sites)
        D = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(sites)) * 1e9
        self.assertGreater(D[sites["is_synthetic"]].min(), 298)  # haversine against UTM metres

    def test_reference_scenario(self):
        sites = add_traffic(build_scenario())
        self.assertEqual(np.bincount(sites["zone"]).tolist(), [260, 240])
        self.assertEqual(
            sites["traffic_category"].value_counts().to_dict(), {"Residential": 253, "Mixed": 205, "Office": 42}
        )
        total = demand_gb(sites).sum(axis=0)
        self.assertEqual(total.argmax(), 128)  # 21:20
        self.assertAlmostEqual(total.max(), 26701.186, places=2)

    def test_manual_shares_are_exact(self):
        sites = build_scenario(real=33, synthetic=0)
        counts = add_traffic(sites, mode="random", percentages=(50, 20, 30))["traffic_category"].value_counts()
        self.assertEqual(counts.sum(), 33)
        self.assertEqual(counts.to_dict(), {"Residential": 16, "Office": 7, "Mixed": 10})

    def test_bad_parameters_are_rejected(self):
        for arguments in ({"real": 5000}, {"real": 0}, {"min_distance_m": 0}):
            with self.assertRaises(ValueError):
                build_scenario(**arguments)
        with self.assertRaises(ValueError):
            add_traffic(build_scenario(real=5, synthetic=0), mode="random", percentages=(80, 30, -10))

    def test_point_outside_both_zones_takes_the_nearest(self):
        barcelona_sea, far_inland = (440_000, 4_580_000), (390_000, 4_600_000)
        self.assertEqual(classify_zones(np.array([barcelona_sea, far_inland])).tolist(), [0, 1])


class PlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sites = add_traffic(build_scenario())
        cls.demand = demand_gb(cls.sites)

    def solve(self, k, methods, sites=None, limits=LIMITS):
        sites = self.sites if sites is None else sites
        demand = demand_gb(sites)
        return {
            method: describe(sites, demand, limits, k, method, pools, assigned)
            for method, pools, assigned in solve(
                project(sites), sites["zone"].to_numpy(), limits, demand, sites["rrh_id"], k, methods
            )
        }

    def test_matches_the_original_study_at_35_pools(self):
        solutions = self.solve(35, ["nearest", "rrh_count", "traffic", "mux"])
        for method, distance, cv, spread, gain in (
            ("nearest", 1.399145, 48.766174, 5.006119, 1.037773), ("rrh_count", 1.599793, 37.250171, 2.569841, 1.053429),
        ):
            summary = solutions[method][0]
            self.assertAlmostEqual(summary["mean_distance_km"], distance, places=5)
            self.assertAlmostEqual(summary["traffic_cv_pct"], cv, places=4)
            self.assertAlmostEqual(summary["rrh_std"], spread, places=5)
            self.assertAlmostEqual(summary["mux_gain"], gain, places=6)
        # Ties are broken differently from the original here, so it is close but not equal.
        self.assertAlmostEqual(solutions["traffic"][0]["traffic_cv_pct"], 33.465, delta=0.05)
        self.assertAlmostEqual(solutions["mux"][0]["mux_gain"], 1.062674, delta=1e-5)

    def test_multiplexing_pairs_rrhs_that_peak_at_different_times(self):
        # RRHs 0 and 1 reach one pool each; 2 and 3 reach both and should join the opposite peak.
        demand = np.array([[10, 0], [0, 10], [0, 10], [10, 0]])
        dist = np.array([[1, 9], [9, 1], [1, 1], [1, 1]])
        assigned = assign_by_multiplexing(dist, np.full(4, 2), demand, np.arange(4))
        self.assertEqual(assigned.tolist(), [0, 1, 0, 1])
        summary, pools, _ = describe(
            build_scenario(real=4, synthetic=0), np.pad(demand, ((0, 0), (0, 142))), [99, 99], 2, "mux", [0, 1], assigned
        )
        self.assertEqual((summary["mux_gain"], summary["capacity_saved_pct"]), (2, 50))
        self.assertEqual(pools["mux_gain"].tolist(), [2, 2])

    def test_every_method_gives_a_valid_solution(self):
        sites = add_traffic(build_scenario(real=90, synthetic=30, seed=3))
        solutions = self.solve(24, list(METHODS), sites, [3.0, 7.0])
        self.assertEqual(list(solutions), list(METHODS))
        for method, (summary, pools, assignments) in solutions.items():
            with self.subTest(method):
                self.assertEqual(summary["over_limit"], 0)
                self.assertTrue(pools["site_id"].is_unique)
                self.assertEqual(np.bincount(pools["zone"], minlength=2).tolist(), zone_quotas(sites["zone"].to_numpy(), 24))
                self.assertEqual(pools["rrh_count"].sum(), len(sites))
                self.assertTrue((assignments["distance_km"] <= assignments["limit_km"] + 1e-9).all())
                peak = demand_gb(sites).sum(axis=0).max()
                self.assertAlmostEqual(pools["peak_load_gb"].sum(), peak, places=6)
        cv = {method: solution[0]["traffic_cv_pct"] for method, solution in solutions.items()}
        self.assertLessEqual(cv["relocated"], cv["traffic"])
        self.assertGreater(solutions["mux_relocated"][0]["mux_gain"], solutions["mux"][0]["mux_gain"])
        self.assertLessEqual(solutions["rrh_count"][0]["rrh_std"], solutions["nearest"][0]["rrh_std"])

    def test_day_curve_agrees_with_the_peak_figure(self):
        summary, _, assignments = self.solve(35, ["nearest"])["nearest"]
        self.assertAlmostEqual(cv_through_day(assignments, self.demand)[128], summary["traffic_cv_pct"])

    def test_too_few_pools_is_reported(self):
        with self.assertRaises(Infeasible):
            self.solve(5, ["nearest"])

    def test_quotas(self):
        self.assertEqual(zone_quotas(np.array([0] * 260 + [1] * 240), 35), [18, 17])
        self.assertEqual(zone_quotas(np.array([0] * 99 + [1]), 10), [9, 1])
        self.assertEqual(zone_quotas(np.zeros(8, dtype=int), 3), [3, 0])
        self.assertEqual(sum(zone_quotas(np.array([0, 1]), 1)), 1)


class RunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        patcher = mock.patch.object(runs, "RUNS", Path(temporary.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.config = copy.deepcopy(runs.DEFAULTS)
        self.config["scenario"].update(real=60, synthetic=0)
        self.config["planning"].update(pool_counts=[2, 20], methods=["nearest", "traffic"], limits_km=[4, 8])

    def test_infeasible_k_is_skipped_and_the_rest_is_kept(self):
        folder = runs.create(self.config, "mi prueba / ../x")
        self.assertEqual(folder.parent, runs.RUNS)
        runs.execute(folder)
        status, tables = runs.status(folder), runs.load(folder)
        self.assertEqual((status["state"], len(status["skipped"])), ("done", 1))
        self.assertEqual(tables["summary"][["k", "method"]].values.tolist(), [[20, "nearest"], [20, "traffic"]])
        self.assertEqual(len(tables["assignments"]), 120)

    def test_invalid_plan_creates_nothing(self):
        for change in ({"pool_counts": []}, {"pool_counts": [61]}, {"methods": ["otro"]}, {"limits_km": [0, 5]}):
            config = copy.deepcopy(self.config)
            config["planning"].update(change)
            with self.subTest(change), self.assertRaises(ValueError):
                runs.create(config)
        self.assertEqual(runs.folders(), [])


if __name__ == "__main__":
    unittest.main()
