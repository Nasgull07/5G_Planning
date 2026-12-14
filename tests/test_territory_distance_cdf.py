from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from test2 import analyze_territory_distance_cdf as reference


class TerritoryDistanceCDFTests(unittest.TestCase):
    def test_no_radius_repair_or_balancing_even_with_remote_rrhs(self):
        X = np.array([[0, 0], [100, 0], [200, 0], [30000, 0], [30100, 0]])
        zones = np.array([0, 0, 0, 1, 1])
        with patch.object(reference.zoned, '_build_feasible_medoids_zoned', side_effect=AssertionError('No repair')):
            with patch.object(reference.zoned, 'balance_bbu_assignments', side_effect=AssertionError('No balancing')):
                selected, info = reference.select_unbounded_medoids(X, zones, [1, 0])
        self.assertEqual(selected, [2])
        self.assertGreater(np.linalg.norm(X-X[selected[0]], axis=1).max()/1000, 6.)
        self.assertTrue(info['local_search_converged'])

    def test_territorial_quotas_and_local_distance_objective_are_preserved(self):
        X = np.random.default_rng(42).uniform(0, 20000, size=(12, 2))
        zones = np.array([0]*7+[1]*5)
        selected, info = reference.select_unbounded_medoids(X, zones, [2, 2])
        self.assertEqual(len(set(selected)), 4)
        self.assertEqual(np.bincount(zones[selected], minlength=2).tolist(), [2, 2])
        self.assertLessEqual(info['total_distance_km'], info['build_total_distance_km']+1e-9)
        self.assertTrue(info['local_search_converged'])
        D = np.linalg.norm(X[:, None]-X[None, :], axis=2)
        cost = D[:, selected].min(axis=1).sum()
        for slot, old in enumerate(selected):
            for candidate in np.flatnonzero(zones==zones[old]):
                if candidate in selected:
                    continue
                trial = selected.copy(); trial[slot] = int(candidate)
                self.assertGreaterEqual(D[:, trial].min(axis=1).sum(), cost-1e-5)

    def test_nearest_pool_search_allows_cross_territory_connections(self):
        X = np.array([[0., 0], [100., 0], [500., 0], [10000., 0]])
        zones = np.array([0, 0, 1, 1])
        rrhs = pd.DataFrame(dict(rrh_id=['a','b','c','d'], site_id=['a','b','c','d'],
            is_synthetic=[False]*4, latitude=[41.3]*4, longitude=[2.,2.001,2.005,2.1]))
        selected, _ = reference.select_unbounded_medoids(X, zones, [1, 1])
        rows, pools = reference.nearest_assignments(rrhs, X, selected, zones,
            [{'name':'Metropolitan'}, {'name':'Rest'}], 2)
        self.assertTrue(rows.loc[2, 'cross_territory_link'])
        self.assertEqual(rows.loc[2, 'territory_id'], 1)
        self.assertEqual(rows.loc[2, 'bbu_territory_id'], 0)
        self.assertAlmostEqual(rows.loc[2, 'nearest_distance_km'], .4)
        self.assertEqual(int(pools.num_assigned_rrhs.sum()), 4)

    def test_percentiles_are_empirical_coverage_radii_without_interpolation(self):
        values = np.arange(20, dtype=float)
        stats = reference.distance_statistics(values)
        self.assertEqual(stats['p90_distance_km'], 17.)
        self.assertEqual(stats['p95_distance_km'], 18.)
        self.assertEqual(stats['p99_distance_km'], 19.)
        self.assertEqual(stats['max_distance_km'], 19.)
        for field, fraction in [('p90', .9), ('p95', .95), ('p99', .99)]:
            self.assertGreaterEqual(float((values<=stats[f'{field}_distance_km']).mean()), fraction)
        self.assertEqual(reference.distance_statistics([0,0,0])['max_distance_km'], 0.)

    def test_invalid_coordinates_quotas_and_k_selections_fail(self):
        with self.assertRaises(ValueError):
            reference.select_unbounded_medoids([[float('nan'), 0]], [0], [1, 0])
        with self.assertRaises(ValueError):
            reference.select_unbounded_medoids([[0, 0], [1, 0]], [0, 1], [2, 0])
        with self.assertRaises(ValueError):
            reference.run_experiment([2, 2])

    def test_csv_png_and_offline_report_use_a_separate_reference_directory(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            scenario, kml = root/'scenario.csv', root/'areas.kml'
            pd.DataFrame(dict(rrh_id=['r1','r2','r3','r4','SYN_RRH_1'],
                latitude=[41.3]*5, longitude=[2.,2.05,2.15,2.3,2.5],
                technology=['4G']*5, is_synthetic=[False]*4+[True])).to_csv(scenario, index=False)
            kml.write_text('''<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
<Placemark><name>Barcelona</name><Polygon><outerBoundaryIs><LinearRing><coordinates>
1.95,41.25 2.2,41.25 2.2,41.4 1.95,41.4 1.95,41.25
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
<Placemark><name>Resto</name><Polygon><outerBoundaryIs><LinearRing><coordinates>
2.2,41.2 2.6,41.2 2.6,41.5 2.2,41.5 2.2,41.2
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>''')
            before = [reference.fingerprint(p) for p in (scenario, kml, Path(reference.zoned.__file__))]
            stats, params, outputs = reference.run_experiment([2, 3], scenario, kml, root/'reference')
            self.assertEqual(len(stats), 4)
            self.assertEqual(params.area1_rrhs.tolist(), [3, 3])
            self.assertEqual(params.area2_rrhs.tolist(), [2, 2])
            self.assertEqual(params.area1_pools.tolist(), [1, 2])
            self.assertEqual(params.radius_constraint.tolist(), ['none']*2)
            self.assertEqual(params.balancing.tolist(), ['none']*2)
            self.assertEqual(params.max_iter.tolist(), [500, 500])
            rows = pd.read_csv(next(p for p in outputs if p.name.endswith('_rrhs.csv')))
            self.assertEqual(len(rows), 10)
            np.testing.assert_allclose(rows.propagation_rtt_us, rows.nearest_distance_km*10)
            document = outputs[-1].read_text()
            self.assertIn('lang="en"', document)
            self.assertEqual(document.count('src="data:image/png;base64,'), 3)
            self.assertIn('not automatically optimal engineering thresholds', document)
            self.assertEqual(len(list((root/'reference').glob('*.csv'))), 4)
            self.assertEqual(len(list((root/'reference').glob('*.png'))), 3)
            self.assertIn('_s1_', outputs[-1].name)
            self.assertEqual(before, [reference.fingerprint(p) for p in (scenario, kml, Path(reference.zoned.__file__))])


if __name__ == '__main__':
    unittest.main()
