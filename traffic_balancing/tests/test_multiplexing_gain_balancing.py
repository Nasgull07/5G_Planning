import math
import unittest

import numpy as np
import pandas as pd

from traffic_balancing.scripts.analyze_realistic_weekday_traffic import (
    TIME_LABELS,
    TRAFFIC_COLUMNS,
)
from traffic_balancing.scripts.multiplexing_gain_balancing import (
    SERVED_STATUS,
    UNSERVED_CAPACITY,
    UNSERVED_DISTANCE,
    balance_by_multiplexing_gain,
    capacity_to_mb_per_10min,
    compute_network_multiplexing_gain,
    compute_pool_multiplexing_gain,
    evaluate_assignment_mg,
)


class MultiplexingGainBalancingTests(unittest.TestCase):
    def test_capacity_unit_conversion_and_validation(self):
        self.assertIsNone(capacity_to_mb_per_10min(None))
        self.assertAlmostEqual(
            capacity_to_mb_per_10min(1.5, unit="gb_per_10min"), 1500.0
        )
        self.assertAlmostEqual(
            capacity_to_mb_per_10min(6.0, unit="gbph"), 1000.0
        )
        with self.assertRaises(ValueError):
            capacity_to_mb_per_10min(0.0)
        with self.assertRaises(ValueError):
            capacity_to_mb_per_10min(-5.0)
        with self.assertRaises(ValueError):
            capacity_to_mb_per_10min(True)

    def test_complementary_office_and_residential_pairing_achieves_mg_two(self):
        # rrh-1 (fixed to BBU_01) peaks in slot 0; rrh-2 (fixed to BBU_02) peaks in slot 1.
        # rrh-3 (flexible) peaks in slot 1, rrh-4 (flexible) peaks in slot 0.
        # Optimal MG pairing places rrh-3 with BBU_01 (slots 0+1 -> peak 10, sum peaks 20 -> MG=2.0)
        # and rrh-4 with BBU_02 (slots 1+0 -> peak 10, sum peaks 20 -> MG=2.0).
        profiles = np.array([
            [10.0, 0.0, 0.0],  # rrh-1: Office
            [0.0, 10.0, 0.0],  # rrh-2: Residential
            [0.0, 10.0, 0.0],  # rrh-3: Residential (can go to BBU_01 or BBU_02)
            [10.0, 0.0, 0.0],  # rrh-4: Office (can go to BBU_01 or BBU_02)
        ])
        dist = np.array([
            [0.5, 9.0],
            [9.0, 0.5],
            [1.0, 1.0],
            [1.0, 1.0],
        ])
        feasible = dist <= 2.0

        assign_df, pool_profiles, stats = balance_by_multiplexing_gain(
            ["rrh-1", "rrh-2", "rrh-3", "rrh-4"],
            ["BBU_01", "BBU_02"],
            dist,
            feasible,
            profiles,
            max_pool_capacity_mb=None,
        )

        self.assertEqual(stats["served_rrhs"], 4)
        self.assertEqual(stats["unserved_distance_rrhs"], 0)
        self.assertEqual(stats["unserved_capacity_rrhs"], 0)
        self.assertAlmostEqual(stats["global_multiplexing_gain"], 2.0)

        by_rrh = assign_df.set_index("rrh_id")
        self.assertEqual(by_rrh.loc["rrh-1", "assignment_stage"], "fixed")
        self.assertEqual(by_rrh.loc["rrh-2", "assignment_stage"], "fixed")
        self.assertEqual(by_rrh.loc["rrh-3", "assigned_bbu_pool"], "BBU_01")
        self.assertEqual(by_rrh.loc["rrh-4", "assigned_bbu_pool"], "BBU_02")
        self.assertAlmostEqual(compute_pool_multiplexing_gain(20.0, pool_profiles[0]), 2.0)
        self.assertAlmostEqual(compute_pool_multiplexing_gain(20.0, pool_profiles[1]), 2.0)

    def test_capacity_constraint_enforced_across_all_slots_and_marks_unserved(self):
        # BBU_01 already gets rrh-1 (peak 8 at slot 0, 2 at slot 1).
        # rrh-2 needs 5 at slot 1 (within cap=10 on BBU_01: 8 at s0, 7 at s1).
        # rrh-3 needs 6 at slot 0 (fits ONLY on BBU_02 since 8+6=14 > 10 on BBU_01).
        # rrh-4 needs 6 at slot 0 -> exceeds cap=10 on BOTH pools -> unserved_capacity.
        # rrh-5 is outside distance limit -> unserved_distance.
        profiles = np.array([
            [8.0, 2.0],
            [1.0, 5.0],
            [6.0, 1.0],
            [6.0, 1.0],
            [1.0, 1.0],
        ])
        dist = np.array([
            [0.5, 9.0],
            [1.0, 9.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [9.0, 9.0],
        ])
        feasible = dist <= 2.0

        assign_df, pool_profiles, stats = balance_by_multiplexing_gain(
            ["rrh-1", "rrh-2", "rrh-3", "rrh-4", "rrh-5"],
            ["BBU_01", "BBU_02"],
            dist,
            feasible,
            profiles,
            max_pool_capacity_mb=10.0,
        )

        by_rrh = assign_df.set_index("rrh_id")
        self.assertEqual(by_rrh.loc["rrh-1", "service_status"], SERVED_STATUS)
        self.assertEqual(by_rrh.loc["rrh-2", "assigned_bbu_pool"], "BBU_01")
        self.assertEqual(by_rrh.loc["rrh-3", "assigned_bbu_pool"], "BBU_02")
        self.assertEqual(by_rrh.loc["rrh-4", "service_status"], UNSERVED_CAPACITY)
        self.assertEqual(by_rrh.loc["rrh-5", "service_status"], UNSERVED_DISTANCE)
        self.assertEqual(stats["served_rrhs"], 3)
        self.assertEqual(stats["unserved_capacity_rrhs"], 1)
        self.assertEqual(stats["unserved_distance_rrhs"], 1)
        self.assertTrue((pool_profiles.max(axis=1) <= 10.0 + 1e-9).all())

    def test_evaluate_assignment_mg_handles_144_slots_and_conserves_served_traffic(self):
        n_slots = len(TRAFFIC_COLUMNS)
        p1 = np.zeros(n_slots)
        p1[0] = 1000.0
        p2 = np.zeros(n_slots)
        p2[10] = 1000.0
        profile_rows = [
            {"rrh_id": "r1", "traffic_category": "Office", **dict(zip(TRAFFIC_COLUMNS, p1))},
            {"rrh_id": "r2", "traffic_category": "Residential", **dict(zip(TRAFFIC_COLUMNS, p2))},
        ]
        profile_df = pd.DataFrame(profile_rows)
        assign_df = pd.DataFrame([
            {
                "rrh_id": "r1",
                "assigned_bbu_pool": "BBU_01",
                "assigned_distance_km": 0.4,
                "service_status": SERVED_STATUS,
            },
            {
                "rrh_id": "r2",
                "assigned_bbu_pool": "BBU_01",
                "assigned_distance_km": 0.6,
                "service_status": SERVED_STATUS,
            },
        ])
        pool_locs = pd.DataFrame([
            {"bbu_pool": "BBU_01"},
            {"bbu_pool": "BBU_02"},
        ])

        summary, pool_metrics, pool_profs = evaluate_assignment_mg(
            assign_df, profile_df, pool_locs, peak_index=0, pool_count=2, strategy="Test MG"
        )

        self.assertAlmostEqual(summary["global_multiplexing_gain"], 2.0)
        self.assertAlmostEqual(summary["capacity_reduction_pct"], 50.0)
        self.assertEqual(summary["active_pools"], 1)
        self.assertEqual(summary["served_rrhs"], 2)
        self.assertAlmostEqual(
            pool_metrics.set_index("assigned_bbu_pool").loc["BBU_01", "multiplexing_gain"],
            2.0,
        )
        self.assertTrue(
            math.isnan(
                pool_metrics.set_index("assigned_bbu_pool").loc["BBU_02", "multiplexing_gain"]
            )
        )
        self.assertAlmostEqual(
            pool_profs[list(TRAFFIC_COLUMNS)].to_numpy(dtype=float).sum(),
            2000.0,
        )
        self.assertAlmostEqual(
            compute_network_multiplexing_gain(2000.0, pool_profs[list(TRAFFIC_COLUMNS)].to_numpy(float)),
            2.0,
        )
        self.assertEqual(len(TIME_LABELS), 144)


if __name__ == "__main__":
    unittest.main()
