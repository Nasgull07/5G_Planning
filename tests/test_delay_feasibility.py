import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_delay_feasibility.py"
spec = importlib.util.spec_from_file_location("delay", SCRIPT)
delay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delay)


def rrh(identifier, x, original="BBU_A"):
    return {"rrh_id": identifier, "longitude": x, "latitude": 0, "bbu_pool": original}


class DelayTests(unittest.TestCase):
    def test_input_resolution_with_and_without_synthetic_rrhs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for s, tag in ((0, "k3"), (50, "k3_s50")):
                with self.assertRaisesRegex(FileNotFoundError, f"rrh_bbu_{tag}_kmedian_assignments.csv"):
                    delay.input_paths(3, s, root)
                processed = root / "data" / "processed"
                processed.mkdir(parents=True, exist_ok=True)
                for name in (f"rrh_bbu_{tag}_kmedian_assignments.csv",
                             f"bbu_pool_{tag}_kmedian_locations.csv"):
                    (processed / name).touch()
                rrhs, pools, actual_tag = delay.input_paths(3, s, root)
                self.assertEqual(actual_tag, tag)
                self.assertTrue(rrhs.is_file() and pools.is_file())
            for k, s in ((0, 0), (3, -1)):
                with self.assertRaises(ValueError):
                    delay.input_paths(k, s, root)

    def setUp(self):
        self.pools = [dict(bbu_pool="BBU_B", longitude=40, latitude=0),
                      dict(bbu_pool="BBU_A", longitude=0, latitude=0)]

    def analyze(self, rows, **kwargs):
        # Exact metric coordinates isolate RTT arithmetic and boundary behavior.
        with patch.object(delay.Transformer, "from_crs") as transformer:
            transformer.return_value.transform.side_effect = lambda x, y: (x * 1000, y * 1000)
            return delay.analyze(rows, self.pools, **kwargs)

    def test_round_trip_strict_boundary_and_unserved(self):
        summaries, links = self.analyze([rrh("near", 10), rrh("boundary", 20)])
        self.assertEqual(summaries[0]["nearest_rtt_us"], 100)
        self.assertEqual(summaries[0]["feasible_pools"], "BBU_A")
        self.assertEqual(summaries[1]["service_status"], "unserved")
        self.assertEqual(summaries[1]["best_feasible_bbu_pool"], "")
        self.assertEqual(summaries[1]["feasible_pool_count"], 0)
        self.assertEqual(links[0]["feasibility_group"], "only_option")
        self.assertEqual(links[1]["feasibility_group"], "infeasible")

    def test_ties_alternatives_and_original_assignment(self):
        summaries, links = self.analyze([rrh("tie", 20, "BBU_B")], max_rtt_us=300)
        self.assertEqual(summaries[0]["best_feasible_bbu_pool"], "BBU_A")
        self.assertTrue(summaries[0]["original_is_feasible"])
        self.assertEqual({row["feasibility_group"] for row in links},
                         {"best_with_alternatives", "alternative"})
        self.assertEqual(sum(row["is_best_feasible"] for row in links), 1)

    def test_route_and_fixed_round_trip_delay(self):
        summaries, _ = self.analyze([rrh("r", 10)], route_factor=1.5, fixed_rtt_us=50)
        self.assertEqual(summaries[0]["nearest_rtt_us"], 200)
        self.assertEqual(summaries[0]["service_status"], "unserved")

    def test_reject_invalid_parameters_and_mismatched_pools(self):
        for parameters in ({"speed_km_s": 0}, {"max_rtt_us": float("nan")},
                           {"route_factor": .5}, {"fixed_rtt_us": -1}):
            with self.assertRaises(ValueError):
                self.analyze([rrh("r", 0)], **parameters)
        with self.assertRaises(ValueError):
            self.analyze([rrh("r", 0, "missing")])

    def test_csv_validation_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rrhs.csv"
            rows = [rrh("r", 2)]
            delay.write_csv(path, rows)
            self.assertEqual(delay.read_locations(path, "rrh_id")[0]["rrh_id"], "r")
            delay.write_csv(path, rows * 2)
            with self.assertRaises(ValueError):
                delay.read_locations(path, "rrh_id")
            path.write_text("rrh_id,latitude,longitude\nr,nan,2\n")
            with self.assertRaises(ValueError):
                delay.read_locations(path, "rrh_id")


if __name__ == "__main__":
    unittest.main()
