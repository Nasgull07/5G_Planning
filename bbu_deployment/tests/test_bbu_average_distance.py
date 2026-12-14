import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bbu_deployment.scripts.bbu_average_distance import (
    allocate_nearest_pools,
    create_map,
    load_scenario_rrhs,
    pool_colors,
    pool_marker_sizes,
)


class BBUAverageDistanceTests(unittest.TestCase):
    def test_loads_scenario_rows_and_rejects_invalid_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "scenario_sites.csv"
            input_path.write_text(
                "latitude,longitude\n41.0,2.0\n41.1,2.1\n",
                encoding="utf-8",
            )
            self.assertEqual(len(load_scenario_rrhs(input_path)), 2)

            input_path.write_text(
                "latitude,longitude\n41.0,2.0\ninvalid,2.1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invalid coordinates"):
                load_scenario_rrhs(input_path)

    def test_assigns_rrhs_to_nearest_medoids_without_a_distance_limit(self):
        coordinates = np.array([
            [0.0, 0.0],
            [1000.0, 0.0],
            [10000.0, 0.0],
            [11000.0, 0.0],
        ])

        medoids, assigned_pools, assigned_distances = allocate_nearest_pools(
            coordinates,
            2,
        )

        self.assertEqual(
            {tuple(coordinates[index]) for index in medoids},
            {(1000.0, 0.0), (10000.0, 0.0)},
        )
        np.testing.assert_array_equal(assigned_pools, [0, 0, 1, 1])
        np.testing.assert_allclose(assigned_distances, [1000, 0, 0, 1000])

        far_apart = np.array([[0.0, 0.0], [100000.0, 0.0]])
        _, one_pool_assignments, distances = allocate_nearest_pools(far_apart, 1)
        np.testing.assert_array_equal(one_pool_assignments, [0, 0])
        self.assertAlmostEqual(float(distances.mean()), 50000.0)

    def test_distance_limit_is_enforced_or_reports_infeasibility(self):
        coordinates = np.array([
            [0.0, 0.0],
            [3000.0, 0.0],
            [6000.0, 0.0],
            [9000.0, 0.0],
        ])
        _, _, distances = allocate_nearest_pools(
            coordinates,
            2,
            max_distance_m=4000,
        )
        self.assertLessEqual(float(distances.max()), 4000)

        with self.assertRaisesRegex(ValueError, "within 4 km"):
            allocate_nearest_pools(
                np.array([[0.0, 0.0], [9000.0, 0.0]]),
                1,
                max_distance_m=4000,
            )

    def test_pool_colors_are_unique_for_45_pools(self):
        colors = pool_colors(45)
        self.assertEqual(len(colors), 45)
        self.assertEqual(len(set(colors)), 45)

    def test_pool_marker_sizes_reflect_assigned_rrh_counts(self):
        assignments = np.array([0] * 60 + [1] * 4)
        loads, marker_sizes = pool_marker_sizes(assignments, 2)

        np.testing.assert_array_equal(loads, [60, 4])
        self.assertGreater(marker_sizes[0], marker_sizes[1] * 20)

    def test_creates_static_map_with_assignments_and_bbu_locations(self):
        rrhs = pd.DataFrame({"rrh_id": ["RRH_01", "RRH_02"]})
        coordinates = np.array([[410000.0, 4580000.0], [411000.0, 4580000.0]])
        medoids = np.array([0])
        assigned_pools = np.array([0, 0])

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            boundary_path = root / "boundary.kml"
            output_path = root / "bbu_average_distance_k1.png"
            boundary_path.write_text(
                "<kml><Document><Polygon><outerBoundaryIs>"
                "<LinearRing><coordinates>"
                "1.8,41.2 2.1,41.2 2.1,41.5 1.8,41.2"
                "</coordinates></LinearRing></outerBoundaryIs></Polygon>"
                "</Document></kml>",
                encoding="utf-8",
            )

            mean_distance_km = create_map(
                rrhs,
                coordinates,
                medoids,
                assigned_pools,
                boundary_path,
                output_path,
            )

            self.assertAlmostEqual(mean_distance_km, 0.5)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
