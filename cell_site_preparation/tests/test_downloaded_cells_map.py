import tempfile
import unittest
from pathlib import Path

from cell_site_preparation.scripts.s1.map_downloaded_cells import (
    create_map,
    read_selected_coordinates,
)


class DownloadedCellMapTests(unittest.TestCase):
    def test_maps_only_selected_sites(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            boundary_path = root / "boundary.kml"
            selected_path = root / "scenario_sites.csv"
            output_path = root / "outputs" / "selected_sites.png"
            selected_path.write_text(
                "latitude,longitude,is_synthetic\n"
                "41.3,1.9,False\n41.4,2.0,True\n",
                encoding="utf-8",
            )
            boundary_path.write_text(
                "<kml><Document><Polygon><outerBoundaryIs>"
                "<LinearRing><coordinates>"
                "1.8,41.2 2.1,41.2 2.1,41.5 1.8,41.2"
                "</coordinates></LinearRing></outerBoundaryIs></Polygon>"
                "</Document></kml>",
                encoding="utf-8",
            )

            self.assertEqual(
                read_selected_coordinates(selected_path),
                {
                    "real": [(41.3, 1.9)],
                    "synthetic": [(41.4, 2.0)],
                },
            )
            self.assertEqual(
                create_map(
                    selected_path,
                    boundary_path,
                    output_path,
                ),
                2,
            )
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_rejects_invalid_selected_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "scenario_sites.csv"
            input_path.write_text(
                "latitude,longitude,is_synthetic\n"
                "41.3,1.9,False\ninvalid,2.0,True\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "record 2"):
                read_selected_coordinates(input_path)

    def test_rejects_unrecognized_synthetic_flag(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "scenario_sites.csv"
            input_path.write_text(
                "latitude,longitude,is_synthetic\n41.3,1.9,unknown\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "is_synthetic"):
                read_selected_coordinates(input_path)


if __name__ == "__main__":
    unittest.main()
