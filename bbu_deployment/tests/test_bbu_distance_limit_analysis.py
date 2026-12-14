import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bbu_deployment.scripts.bbu_distance_limit_analysis import (
    analyze_connectivity_options,
    create_evolution_charts,
    create_pool_option_chart,
    create_rrh_option_chart,
)


class BBUDistanceLimitAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.coordinates = np.array([
            [0.0, 0.0],
            [2000.0, 0.0],
            [4000.0, 0.0],
            [7000.0, 0.0],
            [10000.0, 0.0],
        ])
        self.rrhs = pd.DataFrame({
            "rrh_id": ["RRH_01", "RRH_02", "RRH_03", "RRH_04", "RRH_05"],
        })
        self.medoids = np.array([0, 2, 4])

    def test_classifies_only_nearest_and_alternative_connection_options(self):
        pools, rrhs = analyze_connectivity_options(
            self.rrhs,
            self.coordinates,
            self.medoids,
            max_distance_km=4,
        )
        pools = pools.set_index("bbu_pool")
        rrhs = rrhs.set_index("rrh_id")

        self.assertEqual(
            json.loads(rrhs.loc["RRH_03", "connectable_bbu_pools"]),
            ["BBU_01", "BBU_02"],
        )
        self.assertEqual(
            rrhs.loc["RRH_03", "connection_type"],
            "Nearest BBU with alternatives",
        )
        self.assertEqual(
            json.loads(rrhs.loc["RRH_05", "connectable_bbu_pools"]),
            ["BBU_03"],
        )
        self.assertEqual(
            rrhs.loc["RRH_05", "connection_type"],
            "Only feasible BBU",
        )
        self.assertEqual(
            json.loads(pools.loc["BBU_01", "rrhs_nearest_with_alternatives"]),
            ["RRH_01", "RRH_02"],
        )
        self.assertEqual(
            json.loads(pools.loc["BBU_02", "other_connectable_rrhs"]),
            ["RRH_01", "RRH_02"],
        )
        self.assertEqual(
            json.loads(pools.loc["BBU_03", "other_connectable_rrhs"]),
            ["RRH_04"],
        )

    def test_creates_pool_and_rrh_option_figures(self):
        pools, rrhs = analyze_connectivity_options(
            self.rrhs,
            self.coordinates,
            self.medoids,
            max_distance_km=4,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pool_figure = create_pool_option_chart(
                pools,
                root / "pool_options.png",
                4,
                "Test pool options",
            )
            rrh_figure = create_rrh_option_chart(
                rrhs,
                self.coordinates,
                root / "rrh_options.png",
                4,
                "Test RRH options",
            )
            self.assertTrue(pool_figure.is_file())
            self.assertTrue(rrh_figure.is_file())
            self.assertGreater(pool_figure.stat().st_size, 0)
            self.assertGreater(rrh_figure.stat().st_size, 0)

    def test_creates_comparison_figures_for_distance_and_load_evolution(self):
        summary = pd.DataFrame([
            {
                "pool_count": 2,
                "feasible": True,
                "baseline_mean_distance_km": 2.0,
                "mean_distance_km": 2.1,
                "baseline_p95_distance_km": 3.8,
                "p95_distance_km": 3.5,
                "baseline_max_rrhs_per_bbu": 4,
                "max_rrhs_per_bbu": 3,
                "baseline_std_rrhs_per_bbu": 0.5,
                "std_rrhs_per_bbu": 0.2,
                "baseline_rrhs_with_no_options": 1,
                "rrhs_with_no_options": 0,
                "baseline_rrhs_with_one_option": 2,
                "rrhs_with_one_option": 3,
                "baseline_rrhs_with_multiple_options": 2,
                "rrhs_with_multiple_options": 2,
            }
        ])
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = create_evolution_charts(
                summary,
                {2: np.array([3, 2])},
                {2: np.array([4, 1])},
                temporary_directory,
                4,
            )

            self.assertEqual(len(paths), 3)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
