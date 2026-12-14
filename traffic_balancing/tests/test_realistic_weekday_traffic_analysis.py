import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from traffic_balancing.scripts.analyze_realistic_weekday_traffic import (
    TRAFFIC_CATEGORIES,
    TRAFFIC_COLUMNS,
    plot_rrh_profiles,
    aggregate_pool_traffic,
    build_global_10min_profile,
    build_mean_weekday_traffic,
    build_realistic_profile_data,
    find_global_peak,
    summarize_traffic_balance,
)


class RealisticWeekdayTrafficAnalysisTests(unittest.TestCase):
    def test_builds_realistic_category_totals_and_peak(self):
        scenario = pd.DataFrame([
            {
                "rrh_id": "r1",
                "traffic_category": "Residential",
                "capacity_technology": "4G",
                "phy_capacity_max_mbph": 100.0,
            },
            {
                "rrh_id": "r2",
                "traffic_category": "Office",
                "capacity_technology": "5G",
                "phy_capacity_max_mbph": 200.0,
            },
        ])
        profile_rows = []
        for rrh_id, category, peak_value in (
            ("r1", "Residential", 10.0),
            ("r2", "Office", 20.0),
        ):
            row = {
                "rrh_id": rrh_id,
                "traffic_category": category,
                "capacity_technology": "4G" if rrh_id == "r1" else "5G",
                "phy_capacity_max_mbph": 100.0 if rrh_id == "r1" else 200.0,
            }
            row.update({column: 1.0 for column in TRAFFIC_COLUMNS})
            row[TRAFFIC_COLUMNS[5]] = peak_value
            profile_rows.append(row)

        profile = build_realistic_profile_data(
            scenario,
            pd.DataFrame(profile_rows),
        )
        global_profile = build_global_10min_profile(profile)
        peak_index, peak_traffic = find_global_peak(global_profile)

        self.assertEqual(peak_index, 5)
        self.assertEqual(peak_traffic, 30.0)
        network = global_profile.set_index("traffic_category").loc["Total network"]
        self.assertEqual(network[TRAFFIC_COLUMNS[0]], 2.0)

        stale_profiles = pd.DataFrame(profile_rows)
        stale_profiles.loc[0, "phy_capacity_max_mbph"] = 999.0
        with self.assertRaisesRegex(ValueError, "stale RRH PHY capacities"):
            build_realistic_profile_data(scenario, stale_profiles)

    def test_builds_mean_weekday_traffic_at_ten_minute_resolution(self):
        days = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
        times = [
            f"{index // 6:02d}:{(index % 6) * 10:02d}"
            for index in range(144)
        ]
        loads = pd.DataFrame([
            {
                "rrh_id": "r1",
                "day_of_week": day,
                "time": time,
                "traffic_load_mbph": 60.0,
            }
            for day in days
            for time in times
        ])
        scenario = pd.DataFrame([{
            "rrh_id": "r1",
            "site_id": "r1",
            "traffic_category": "Residential",
            "capacity_technology": "4G",
            "phy_capacity_max_mbph": 60.0,
        }])

        profile = build_mean_weekday_traffic(loads, scenario)

        self.assertEqual(len(TRAFFIC_COLUMNS), 144)
        self.assertEqual(profile.loc[0, TRAFFIC_COLUMNS[0]], 10.0)
        self.assertEqual(profile.loc[0, TRAFFIC_COLUMNS[-1]], 10.0)

    def test_aggregates_pool_traffic_and_reports_variation(self):
        profile = pd.DataFrame([
            {
                "rrh_id": "r1",
                **{column: 10.0 for column in TRAFFIC_COLUMNS},
            },
            {
                "rrh_id": "r2",
                **{column: 30.0 for column in TRAFFIC_COLUMNS},
            },
        ])
        assignments = pd.DataFrame([
            {
                "pool_count": 2,
                "scenario": "Area split, nearest-pool assignment",
                "rrh_id": "r1",
                "assigned_bbu_pool": "BBU_01",
            },
            {
                "pool_count": 2,
                "scenario": "Area split, nearest-pool assignment",
                "rrh_id": "r2",
                "assigned_bbu_pool": "BBU_02",
            },
        ])

        pool_traffic = aggregate_pool_traffic(profile, assignments)
        balance = summarize_traffic_balance(pool_traffic)

        self.assertEqual(len(pool_traffic), 2)
        self.assertEqual(len(balance), 144)
        self.assertEqual(balance.iloc[0]["time"], "00:00")
        self.assertAlmostEqual(balance.iloc[0]["traffic_cv_pct"], 50.0)
        self.assertAlmostEqual(balance.iloc[0]["network_traffic_mb"], 40.0)

    def test_plots_six_group_profiles_as_colored_traces_in_one_figure(self):
        profile_rows = []
        for technology in ("4G", "5G"):
            for category in TRAFFIC_CATEGORIES:
                row = {
                    "rrh_id": f"{technology}_{category}",
                    "capacity_technology": technology,
                    "traffic_category": category,
                }
                row.update({column: 10.0 for column in TRAFFIC_COLUMNS})
                profile_rows.append(row)
        additional_rrh = dict(profile_rows[0])
        additional_rrh["rrh_id"] = "additional_4G_residential"
        additional_rrh[TRAFFIC_COLUMNS[0]] = 20.0
        profile_rows.append(additional_rrh)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "weekday_profiles.png"
            previous_figures = set(plt.get_fignums())
            with patch("matplotlib.pyplot.close"):
                figures = plot_rrh_profiles(pd.DataFrame(profile_rows), output)
            created_figures = set(plt.get_fignums()) - previous_figures
            try:
                self.assertEqual(figures, [output])
                self.assertTrue(output.is_file())
                self.assertEqual(
                    {path.name for path in Path(temporary_directory).iterdir()},
                    {"weekday_profiles.png"},
                )
                self.assertEqual(len(created_figures), 1)
                figure = plt.figure(next(iter(created_figures)))
                self.assertEqual(len(figure.axes), 1)
                self.assertEqual(len(figure.axes[0].lines), 6)
                self.assertEqual(
                    {
                        line.get_label().split(" (n=")[0]
                        for line in figure.axes[0].lines
                    },
                    {
                        f"{technology} · {category}"
                        for technology in ("4G", "5G")
                        for category in TRAFFIC_CATEGORIES
                    },
                )
            finally:
                for figure_number in previous_figures | created_figures:
                    plt.close(figure_number)


if __name__ == "__main__":
    unittest.main()
