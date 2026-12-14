import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bbu_deployment.scripts.bbu_area_proportional_cdf import (
    create_area_cdf,
    nearest_pool_assignments,
)


class BBUAreaProportionalCDFTests(unittest.TestCase):
    def test_rrhs_can_select_a_nearest_pool_in_the_other_area(self):
        rrhs = pd.DataFrame({
            "rrh_id": ["RRH_01", "RRH_02", "RRH_03", "RRH_04"],
        })
        coordinates = np.array([
            [0.0, 0.0],
            [9_000.0, 0.0],
            [10_000.0, 0.0],
            [11_000.0, 0.0],
        ])
        territories = [
            {"name": "Area 1"},
            {"name": "Area 2"},
        ]

        assignments, distances = nearest_pool_assignments(
            rrhs,
            coordinates,
            pool_indices=np.array([0, 2]),
            zone_ids=np.array([0, 0, 1, 1]),
            pool_zone_ids=np.array([0, 1]),
            territories=territories,
        )

        self.assertEqual(assignments.loc[1, "nearest_bbu_pool"], "BBU_02")
        self.assertTrue(assignments.loc[1, "cross_area_link"])
        self.assertFalse(assignments.loc[2, "cross_area_link"])
        self.assertEqual(distances[1, 1], 1_000.0)

    def test_creates_area_and_overall_cdf_panels(self):
        distance_data = pd.DataFrame([
            {
                "pool_count": pool_count,
                "rrh_area_id": area_id,
                "distance_to_nearest_bbu_km": distance,
            }
            for pool_count in (25, 30, 35, 40, 45)
            for area_id in (1, 2)
            for distance in (1.0, 2.0)
        ])
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = create_area_cdf(
                distance_data,
                np.array([2, 2]),
                np.array([50.0, 50.0]),
                [{"name": "Inner"}, {"name": "Outer"}],
                Path(temporary_directory) / "area_cdf.png",
            )

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
