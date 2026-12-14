import tempfile
import unittest
from pathlib import Path

import pandas as pd

from traffic_characterization.scripts.generate_traffic_classification_png import (
    create_static_map,
)


class TrafficClassificationMapTests(unittest.TestCase):
    def test_creates_map_with_counts_for_each_traffic_category(self):
        classification = pd.DataFrame({
            "rrh_id": ["RRH_01", "RRH_02", "RRH_03", "RRH_04"],
            "latitude": [41.3, 41.4, 41.35, 41.38],
            "longitude": [1.9, 2.0, 1.95, 1.98],
            "traffic_category": [
                "Residential",
                "Office",
                "Mixed",
                "Residential",
            ],
        })

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            boundary_file = root / "boundary.kml"
            output_file = root / "traffic_map.png"
            boundary_file.write_text(
                "<kml><Document><Polygon><outerBoundaryIs>"
                "<LinearRing><coordinates>"
                "1.8,41.2 2.1,41.2 2.1,41.5 1.8,41.2"
                "</coordinates></LinearRing></outerBoundaryIs></Polygon>"
                "</Document></kml>",
                encoding="utf-8",
            )

            counts = create_static_map(
                classification,
                boundary_file,
                output_file,
            )

            self.assertEqual(
                counts.to_dict(),
                {"Residential": 2, "Office": 1, "Mixed": 1},
            )
            self.assertTrue(output_file.is_file())
            self.assertGreater(output_file.stat().st_size, 0)

    def test_rejects_unknown_traffic_categories(self):
        classification = pd.DataFrame({
            "rrh_id": ["RRH_01"],
            "latitude": [41.3],
            "longitude": [1.9],
            "traffic_category": ["Unknown"],
        })

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            boundary_file = root / "boundary.kml"
            boundary_file.write_text("<kml/>", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Invalid traffic categories"):
                create_static_map(
                    classification,
                    boundary_file,
                    root / "traffic_map.png",
                )


if __name__ == "__main__":
    unittest.main()
