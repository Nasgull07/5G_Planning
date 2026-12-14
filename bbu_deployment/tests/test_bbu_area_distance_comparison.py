import unittest

import numpy as np

from bbu_deployment.scripts.bbu_area_distance_comparison import (
    select_area_constrained_medoids,
)


class BBUAreaDistanceComparisonTests(unittest.TestCase):
    def test_selects_proportional_medoids_with_per_area_limits(self):
        coordinates = np.array([
            [0.0, 0.0],
            [1000.0, 0.0],
            [2000.0, 0.0],
            [10000.0, 0.0],
            [11000.0, 0.0],
            [12000.0, 0.0],
        ])
        zone_ids = np.array([0, 0, 0, 1, 1, 1])
        limits = np.array([1500.0, 1500.0, 1500.0, 2500.0, 2500.0, 2500.0])

        medoids = select_area_constrained_medoids(
            coordinates,
            zone_ids,
            [1, 1],
            limits,
        )

        np.testing.assert_array_equal(
            np.bincount(zone_ids[medoids], minlength=2),
            [1, 1],
        )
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
