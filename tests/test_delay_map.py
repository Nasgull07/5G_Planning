import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "create_delay_assignment_map.py"
spec = importlib.util.spec_from_file_location("delay_map", SCRIPT)
maps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maps)


class MapTests(unittest.TestCase):
    def fixture(self, root):
        directory = root / "output" / "delay"
        directory.mkdir(parents=True)
        processed = root / "data" / "processed"
        processed.mkdir(parents=True)
        paths = dict(summary=directory / "rrh_delay_k1_summary.csv",
                     links=directory / "rrh_pool_k1_links.csv",
                     pools=processed / "bbu_pool_k1_kmedian_locations.csv")
        summaries, links = [], []
        for identifier, served in (("real<1>", True), ("real2", False)):
            summaries.append(dict(
                rrh_id=identifier, latitude=41.4, longitude=2.1, is_synthetic=False,
                original_bbu_pool="BBU_01", nearest_bbu_pool="BBU_01",
                nearest_distance_km=1 if served else 30, nearest_rtt_us=10 if served else 300,
                best_feasible_bbu_pool="BBU_01" if served else "",
                feasible_pool_count=1 if served else 0,
                feasible_pools="BBU_01" if served else "",
                service_status="served" if served else "unserved"))
            links.append(dict(rrh_id=identifier, bbu_pool="BBU_01",
                              distance_km=1 if served else 30, rtt_us=10 if served else 300,
                              is_feasible=served, is_best_feasible=served))
        pools = [dict(bbu_pool="BBU_01", latitude=41.5, longitude=2.2)]
        for key, rows in (("summary", summaries), ("links", links), ("pools", pools)):
            with paths[key].open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        return paths

    def test_filename_resolution_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "rrh_delay_k15_s50_summary.csv"):
                maps.input_paths(15, 50, root)
            self.fixture(root)
            paths, output = maps.input_paths(1, 0, root)
            self.assertEqual(paths["summary"].name, "rrh_delay_k1_summary.csv")
            self.assertEqual(output, root / "output/delay/rrh_delay_k1_map.html")
            with self.assertRaises(ValueError):
                maps.input_paths(0, 0, root)

    def test_render_served_unserved_and_escaped_identifier(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            rrhs, pools, links = maps.load_inputs(paths, 1, 0)
            output = Path(directory) / "map.html"
            maps.create_map(rrhs, pools, links, output)
            page = output.read_text()
            self.assertEqual(page.count("L.polyline("), 1)
            self.assertEqual(page.count("L.circleMarker("), 1)
            self.assertIn("Served: 1 | Unserved: 1", page)
            self.assertIn("real&lt;1&gt;", page)
            self.assertIn('"Feasible alternatives"', page)

    def test_reject_mismatched_counts_and_incomplete_links(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "K/S"):
                maps.load_inputs(paths, 1, 50)
            lines = paths["links"].read_text().splitlines()
            paths["links"].write_text("\n".join(lines[:-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                maps.load_inputs(paths, 1, 0)


if __name__ == "__main__":
    unittest.main()
