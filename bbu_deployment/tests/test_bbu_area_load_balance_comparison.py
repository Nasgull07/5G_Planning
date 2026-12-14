import unittest

import numpy as np
import pandas as pd

from bbu_deployment.scripts.bbu_area_load_balance_comparison import (
    assign_area_rrh_count_balanced_rrhs,
    select_rrh_count_balanced_area_medoids,
)


class BBUAreaLoadBalanceComparisonTests(unittest.TestCase):
    def test_rrh_count_balancing_reduces_per_pool_counts_within_distance_limits(self):
        coordinates = np.array([
            [0.0, 0.0],
            [500.0, 0.0],
            [1000.0, 0.0],
            [1500.0, 0.0],
            [2000.0, 0.0],
            [10000.0, 0.0],
        ])
        rrhs = pd.DataFrame({
            "rrh_id": [f"R{index}" for index in range(len(coordinates))],
            "latitude": np.zeros(len(coordinates)),
            "longitude": np.zeros(len(coordinates)),
        })
        zones = np.array([0, 0, 0, 0, 0, 1])
        territories = [{"name": "Area 1"}, {"name": "Area 2"}]
        limits = np.full(len(coordinates), 10000.0)

        assignments, pools = assign_area_rrh_count_balanced_rrhs(
            rrhs,
            coordinates,
            zones,
            territories,
            medoids=[0, 5],
            max_dist_per_rrh_m=limits,
        )

        loads = pools["num_assigned_rrhs"].to_numpy()
        self.assertLessEqual(int(loads.max() - loads.min()), 1)
        self.assertTrue(np.all(assignments["distance_to_bbu_km"] * 1000 <= limits))

    def test_rrh_count_balanced_placement_preserves_quotas_and_distance_caps(self):
        coordinates = np.array([
            [0.0, 0.0],
            [1000.0, 0.0],
            [2000.0, 0.0],
            [10000.0, 0.0],
            [11000.0, 0.0],
            [12000.0, 0.0],
        ])
        zones = np.array([0, 0, 0, 1, 1, 1])
        limits = np.array([1500.0, 1500.0, 1500.0, 2500.0, 2500.0, 2500.0])

        medoids = select_rrh_count_balanced_area_medoids(
            coordinates,
            zones,
            [1, 1],
            limits,
            balance_weight=150.0,
        )

        np.testing.assert_array_equal(np.bincount(zones[medoids], minlength=2), [1, 1])
        nearest = np.min(
            np.linalg.norm(
                coordinates[:, np.newaxis, :]
                - coordinates[medoids][np.newaxis, :, :],
                axis=2,
            ),
            axis=1,
        )
        self.assertTrue(np.all(nearest <= limits))


if __name__ == "__main__":
    unittest.main()
