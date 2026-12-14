import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from traffic_balancing.scripts.traffic_balancing_report_figures import (
    SENSITIVITY_TIMES,
    _plot_hour_sensitivity,
)


class TrafficBalancingReportFiguresTests(unittest.TestCase):
    def test_hour_sensitivity_uses_current_peak_as_reference(self):
        peak_assignment = pd.DataFrame([
            {"rrh_id": "rrh-1", "assigned_bbu_pool": "BBU_01"},
            {"rrh_id": "rrh-2", "assigned_bbu_pool": "BBU_02"},
        ])
        alternate_assignment = pd.DataFrame([
            {"rrh_id": "rrh-1", "assigned_bbu_pool": "BBU_02"},
            {"rrh_id": "rrh-2", "assigned_bbu_pool": "BBU_01"},
        ])
        peak_time = "21:20"

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "sensitivity.png"
            result_file = Path(temporary_directory) / "sensitivity.csv"
            with patch(
                "traffic_balancing.scripts.traffic_balancing_report_figures"
                "._run_traffic_assignment",
                return_value=alternate_assignment,
            ) as assign_at_other_time:
                result = _plot_hour_sensitivity(
                    records=None,
                    profiles={"Realistic mix": None},
                    rrh_ids=["rrh-1", "rrh-2"],
                    peak_assignment=peak_assignment,
                    peak_time=peak_time,
                    output=output,
                    result_file=result_file,
                )

            expected_times = tuple(
                dict.fromkeys((*SENSITIVITY_TIMES, peak_time))
            )
            self.assertEqual(result["time"].tolist(), list(expected_times))
            self.assertTrue(output.is_file())
            self.assertTrue(result_file.is_file())
            self.assertEqual(set(result["reference_peak_time"]), {peak_time})
            peak_row = result.loc[result["time"] == peak_time].iloc[0]
            self.assertEqual(peak_row["rrhs_changed_from_peak"], 0)
            other_times = result.loc[result["time"] != peak_time]
            self.assertTrue((other_times["rrhs_changed_from_peak"] == 2).all())
            self.assertEqual(assign_at_other_time.call_count, len(result) - 1)


if __name__ == "__main__":
    unittest.main()
