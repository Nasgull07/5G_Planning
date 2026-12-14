import tempfile
import unittest
from pathlib import Path

import numpy as np

from bbu_deployment.scripts.plot_nearest_bbu_distance_cdf import (
    calculate_nearest_distances,
    create_cdf_plot,
    save_distance_table,
)


class NearestBBUDistanceCDFTests(unittest.TestCase):
    def test_calculates_distance_to_nearest_pools_for_each_pool_count(self):
        coordinates = np.array([
            [0.0, 0.0],
            [1000.0, 0.0],
            [10000.0, 0.0],
            [11000.0, 0.0],
        ])

        distances = calculate_nearest_distances(
            ["RRH_01", "RRH_02", "RRH_03", "RRH_04"],
            coordinates,
            pool_counts=(2, 4),
        )

        np.testing.assert_allclose(distances[2], [1, 0, 0, 1])
        np.testing.assert_allclose(distances[4], [0, 0, 0, 0])

    def test_creates_cdf_and_per_rrh_distance_table(self):
        rrh_ids = ["RRH_01", "RRH_02", "RRH_03"]
        distances = {
            25: np.array([0.1, 0.2, 0.4]),
            30: np.array([0.05, 0.15, 0.3]),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plot_path = create_cdf_plot(distances, root / "cdf.png")
            csv_path = save_distance_table(
                rrh_ids,
                distances,
                root / "distances.csv",
            )

            self.assertTrue(plot_path.is_file())
            self.assertGreater(plot_path.stat().st_size, 0)
            self.assertEqual(
                csv_path.read_text(encoding="utf-8").splitlines()[0],
                "rrh_id,nearest_distance_k25_km,nearest_distance_k30_km",
            )

    def test_rejects_mismatched_rrh_ids_and_coordinates(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            calculate_nearest_distances(
                ["RRH_01"],
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                pool_counts=(1,),
            )


if __name__ == "__main__":
    unittest.main()
