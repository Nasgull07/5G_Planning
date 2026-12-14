import unittest

import numpy as np

from traffic_balancing.experiments.bbu_relocation.scripts.optimize_existing_rrh_sites import (
    _greedy_assignment,
    _score_assignment,
)


class BbuRelocationExperimentTests(unittest.TestCase):
    def test_assignment_uses_only_positions_within_each_area_limit(self):
        distances = np.array([
            [0.5, 1.5],
            [1.5, 0.4],
            [0.6, 0.6],
        ])

        result = _greedy_assignment(
            position_indices=np.array([0, 1]),
            distances_km=distances,
            distance_limits_km=np.array([1.0, 1.0, 1.0]),
            loads=np.array([6.0, 4.0, 2.0]),
            rrh_ids=["rrh-1", "rrh-2", "rrh-3"],
            pool_ids=["BBU_01", "BBU_02"],
        )

        self.assertIsNotNone(result)
        self.assertEqual(len(result["assigned"]), 3)
        self.assertTrue((result["distances_km"] <= 1.0).all())
        self.assertTrue(np.isfinite(_score_assignment(result)).all())

    def test_rejects_candidate_layout_that_leaves_an_rrh_uncovered(self):
        result = _greedy_assignment(
            position_indices=np.array([0, 1]),
            distances_km=np.array([
                [0.5, 1.5],
                [1.5, 0.4],
                [1.2, 1.3],
            ]),
            distance_limits_km=np.array([1.0, 1.0, 1.0]),
            loads=np.array([6.0, 4.0, 2.0]),
            rrh_ids=["rrh-1", "rrh-2", "rrh-3"],
            pool_ids=["BBU_01", "BBU_02"],
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
