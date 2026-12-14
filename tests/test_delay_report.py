import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_delay_report.py"
spec = importlib.util.spec_from_file_location("delay_report", SCRIPT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ReportTests(unittest.TestCase):
    def fixture(self, root):
        directory = root / "output/delay"
        directory.mkdir(parents=True)
        summary = directory / "rrh_delay_k2_summary.csv"
        links = directory / "rrh_pool_k2_links.csv"
        summaries, pairs = [], []
        # Only option, best with alternative, and no feasible connection.
        for identifier, distances in (("one", (1, 25)), ("two", (2, 3)), ("none<script>", (25, 30))):
            options = [f"BBU_{i+1}" for i, d in enumerate(distances) if d < 20]
            summaries.append(dict(rrh_id=identifier, is_synthetic=False,
                                  service_status="served" if options else "unserved",
                                  nearest_bbu_pool="BBU_1", nearest_distance_km=distances[0],
                                  nearest_rtt_us=distances[0]*10,
                                  best_feasible_bbu_pool=options[0] if options else "",
                                  feasible_pool_count=len(options), feasible_pools=";".join(options)))
            for i, d in enumerate(distances):
                pairs.append(dict(rrh_id=identifier, bbu_pool=f"BBU_{i+1}", distance_km=d,
                                  rtt_us=d*10, is_feasible=d < 20,
                                  is_best_feasible=bool(options) and i == 0))
        for path, rows in ((summary, summaries), (links, pairs)):
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        return summary, links

    def test_cdf_includes_ties_and_zero_distances(self):
        xs, ys = report.empirical_cdf([0, 1, 1, 3])
        self.assertEqual(xs, [0, 0, 1, 3])
        self.assertEqual(ys, [0, .25, .75, 1])

    def test_exclusive_groups_and_offline_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary, links = self.fixture(root)
            rrhs, pools, groups = report.load_inputs(summary, links, 2, 0)
            self.assertEqual(groups["BBU_1"]["only_option"], ["one"])
            self.assertEqual(groups["BBU_1"]["best_with_alternatives"], ["two"])
            self.assertEqual(groups["BBU_2"]["alternative"], ["two"])
            self.assertEqual(sum(len(ids) for pool in groups.values() for ids in pool.values()), 3)
            output = root / "report.html"
            report.generate_report(rrhs, pools, groups, output, 2, 0)
            page = output.read_text()
            self.assertEqual(page.count("<svg"), 3)
            self.assertIn("66.67%", page)
            self.assertIn("none&lt;script&gt;", page)
            self.assertNotIn("<script", page)
            self.assertNotIn("<img", page)
            self.assertEqual(report.input_paths(2, 0, root)[2].name, "rrh_delay_k2_report.html")
            with self.assertRaises(FileNotFoundError):
                report.input_paths(2, 50, root)

    def test_invalid_counts_and_incomplete_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, links = self.fixture(Path(directory))
            for k, s in ((1, 0), (2, 50)):
                with self.assertRaises(ValueError):
                    report.load_inputs(summary, links, k, s)
            rows = links.read_text().splitlines()
            links.write_text("\n".join(rows[:-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "incompleta"):
                report.load_inputs(summary, links, 2, 0)


if __name__ == "__main__":
    unittest.main()
