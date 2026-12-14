import contextlib
import importlib.util
import io
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/bbu_initial_assignment_kmedian.py"
spec = importlib.util.spec_from_file_location("bbu", SCRIPT)
bbu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bbu)


def points(kilometers):
    return np.column_stack((np.array(kilometers) * 1000, np.zeros(len(kilometers))))


class CoverageTests(unittest.TestCase):
    def assert_coverage(self, coordinates, selected, k, radius=4):
        self.assertEqual(len(set(selected)), k)
        distance = np.linalg.norm(coordinates[:, None] - coordinates[selected], axis=2)
        self.assertTrue((distance.min(axis=1) <= radius * 1000).all())

    def test_relocates_median_to_cover_outlier_and_includes_boundary(self):
        coordinates = points([0, 0, 0, 4, 8])
        selected = bbu.k_medoids_kmedian(coordinates, 1)
        self.assertEqual(selected, [3])
        self.assert_coverage(coordinates, selected, 1)

    def test_global_repair_and_swaps_preserve_coverage(self):
        coordinates = points([0, 0, 4, 8, 20, 24, 28, 28])
        selected = bbu.k_medoids_kmedian(coordinates, 2)
        self.assert_coverage(coordinates, selected, 2)
        self.assertEqual(set(selected), {2, 5})

    def test_agrees_with_exhaustive_feasibility_on_small_instance(self):
        coordinates = points([0, 3, 6, 9, 18, 21, 24])
        distance = np.linalg.norm(coordinates[:, None] - coordinates, axis=2)
        for k in range(1, 5):
            feasible = any(np.all(distance[:, chosen].min(axis=1) <= 4000)
                           for chosen in combinations(range(len(coordinates)), k))
            if feasible:
                self.assert_coverage(coordinates, bbu.k_medoids_kmedian(coordinates, k), k)
            else:
                with self.assertRaisesRegex(ValueError, "infeasible"):
                    bbu.k_medoids_kmedian(coordinates, k)

    def test_all_sites_selected_and_custom_radius(self):
        coordinates = points([0, 10, 20])
        self.assert_coverage(coordinates, bbu.k_medoids_kmedian(coordinates, 3), 3)
        selected = bbu.k_medoids_kmedian(coordinates, 1, max_distance_km=10)
        self.assertEqual(selected, [1])

    def test_timeout_is_not_reported_as_infeasibility(self):
        from types import SimpleNamespace
        result = SimpleNamespace(x=None, status=1, message="Time limit reached")
        with patch("scipy.optimize.milp", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "does not prove infeasibility"):
                bbu.k_medoids_kmedian(points([0, 20]), 1)

    def test_invalid_parameters(self):
        for parameters in ({"max_distance_km": 0}, {"max_distance_km": np.nan},
                           {"coverage_time_limit": -1}):
            with self.assertRaises(ValueError):
                bbu.k_medoids_kmedian(points([0, 1]), 1, **parameters)

    def test_cli_does_not_overwrite_results_when_infeasible(self):
        rrhs = pd.DataFrame({"is_synthetic": [False, False]})
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "rrh_bbu_k1_kmedian_assignments.csv"
            target.write_text("previous experiment\n")
            args = [str(SCRIPT), "-k", "1", "--data_output_dir", directory,
                    "--html_output_dir", str(Path(directory) / "maps")]
            with patch("sys.argv", args), patch.object(bbu, "load_rrhs", return_value=rrhs), \
                    patch.object(bbu, "project_coordinates", return_value=points([0, 20])), \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    bbu.main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(target.read_text(), "previous experiment\n")
            self.assertFalse((Path(directory) / "maps").exists())


if __name__ == "__main__":
    unittest.main()
