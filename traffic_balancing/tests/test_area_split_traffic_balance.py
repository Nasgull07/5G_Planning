import unittest

import pandas as pd
from pyproj import Transformer

from traffic_balancing.scripts.balance_area_split_traffic import (
    build_area_constrained_records,
)


class AreaSplitTrafficBalanceTests(unittest.TestCase):
    def setUp(self):
        transformer = Transformer.from_crs(
            "EPSG:4326",
            "EPSG:25831",
            always_xy=True,
        )
        self.easting, self.northing = transformer.transform(2.0, 41.0)
        self.assignments = pd.DataFrame([{
            "rrh_id": "rrh-1",
            "rrh_area_id": 1,
            "distance_limit_km": 2.0,
            "assigned_bbu_pool": "BBU_01",
            "connectable_bbu_pools": '["BBU_01"]',
            "num_connectable_bbu_pools": 1,
        }])
        self.scenario_sites = pd.DataFrame([{
            "rrh_id": "rrh-1",
            "latitude": 41.0,
            "longitude": 2.0,
        }])

    def test_builds_exact_distance_for_feasible_pool(self):
        pools = pd.DataFrame([{
            "bbu_pool": "BBU_01",
            "easting_m": self.easting,
            "northing_m": self.northing,
        }])

        records = build_area_constrained_records(
            self.assignments,
            pools,
            self.scenario_sites,
        )

        self.assertEqual(records[0]["feasible_pool_count"], 1)
        self.assertAlmostEqual(records[0]["feasible_distances_km"][0], 0.0)

    def test_rejects_candidate_outside_area_limit(self):
        pools = pd.DataFrame([{
            "bbu_pool": "BBU_01",
            "easting_m": self.easting + 2001,
            "northing_m": self.northing,
        }])

        with self.assertRaisesRegex(ValueError, "beyond its 2 km limit"):
            build_area_constrained_records(
                self.assignments,
                pools,
                self.scenario_sites,
            )


if __name__ == "__main__":
    unittest.main()
