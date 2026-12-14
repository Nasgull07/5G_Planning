from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from test2 import analyze_territory_k_sweep as sweep


class TerritoryKSweepTests(unittest.TestCase):
    def test_inclusive_k_range_and_invalid_arguments(self):
        self.assertEqual(sweep.k_range(20,40,1),list(range(20,41)))
        self.assertEqual(sweep.k_range(20,40,5),[20,25,30,35,40])
        for values in [(20,40,0),(40,20,1),(0,40,1)]:
            with self.assertRaises(ValueError):
                sweep.k_range(*values)

    def test_overlay_has_a_separate_complete_ecdf_per_k_and_territory(self):
        rows=pd.DataFrame([dict(k=k,territory_id=z,nearest_distance_km=value)
            for k in [20,21] for z in [0,1] for value in [0.,1.,8.]])
        figure=sweep.plot_cdf_overlay(rows,[{'name':'Barcelona'},{'name':'Resto'}],[20,21])
        try:
            for z,axis in enumerate(figure.axes[:2]):
                self.assertEqual(len(axis.lines),2)
                self.assertGreaterEqual(axis.get_xlim()[1],8.)
                for k,line in zip([20,21],axis.lines):
                    self.assertEqual(line.get_gid(),f'cdf-k{k}-area{z}')
                    self.assertEqual(len(line.get_xdata()),4)
                    self.assertEqual(line.get_ydata()[-1],1.)
        finally:
            plt.close(figure)

    def test_consolidated_outputs_and_interactive_report_reuse_reference_without_changing_it(self):
        with TemporaryDirectory() as name:
            root=Path(name);scenario=root/'scenario.csv';kml=root/'areas.kml'
            pd.DataFrame(dict(rrh_id=['r1','r2','r3','r4','SYN_RRH_1'],latitude=[41.3]*5,
                longitude=[2.,2.05,2.15,2.3,2.5],technology=['4G']*5,
                is_synthetic=[False]*4+[True])).to_csv(scenario,index=False)
            kml.write_text('''<kml><Document>
<Placemark><name>Barcelona</name><Polygon><outerBoundaryIs><LinearRing><coordinates>
1.95,41.25 2.2,41.25 2.2,41.4 1.95,41.4 1.95,41.25
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
<Placemark><name>Resto</name><Polygon><outerBoundaryIs><LinearRing><coordinates>
2.2,41.2 2.6,41.2 2.6,41.5 2.2,41.5 2.2,41.2
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>''')
            files=[scenario,kml,Path(sweep.reference.__file__),Path(sweep.reference.zoned.__file__)]
            before=[sweep.reference.fingerprint(p) for p in files]
            with patch.object(sweep.reference,'run_experiment',side_effect=AssertionError('Do not alter/use the old per-K report runner')):
                summary,runs,outputs=sweep.run_sweep(2,3,1,scenario,kml,root/'sweep')
            self.assertEqual(len(summary),4)
            self.assertEqual(runs.k.tolist(),[2,3])
            self.assertEqual(runs.area1_pools.tolist(),[1,2])
            self.assertTrue(runs.local_search_converged.all())
            self.assertEqual(runs.radius_constraint.tolist(),['none']*2)
            self.assertEqual(runs.balancing.tolist(),['none']*2)
            rows=pd.read_csv(next(p for p in outputs if p.name.endswith('_rrhs.csv')))
            self.assertEqual(len(rows),10)
            self.assertGreater(rows.nearest_distance_km.max(),6.)
            self.assertEqual(len(outputs),8)
            self.assertEqual(len(list((root/'sweep').glob('*.csv'))),4)
            self.assertEqual(len(list((root/'sweep').glob('*.png'))),3)
            document=outputs[-1].read_text()
            self.assertIn('lang="en"',document)
            self.assertIn('data-k="2"',document)
            self.assertIn('data-k="3"',document)
            self.assertIn('id="cdf-k2-area0"',document)
            self.assertIn('id="cdf-k3-area1"',document)
            self.assertIn('does not declare a unique optimal K',document)
            self.assertIn('src="data:image/png;base64,',document)
            self.assertEqual(before,[sweep.reference.fingerprint(p) for p in files])


if __name__=='__main__':
    unittest.main()
