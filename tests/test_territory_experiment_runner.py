from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from test2.run_territory_experiment import run_experiment


def inputs(root):
    csv_path, kml_path = root/'scenario.csv', root/'areas.kml'
    pd.DataFrame(dict(rrh_id=['a','b','c','d'], latitude=[41.3]*4,
        longitude=[2.,2.01,2.1,2.11], technology=['4G']*4,
        is_synthetic=[False]*4)).to_csv(csv_path,index=False)
    kml_path.write_text('''<kml><Document>
<Placemark><name>Barcelona</name><Polygon><outerBoundaryIs><LinearRing><coordinates>
1.99,41.29 2.02,41.29 2.02,41.31 1.99,41.31 1.99,41.29
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
<Placemark><name>Resto</name><Polygon><outerBoundaryIs><LinearRing><coordinates>
2.08,41.28 2.12,41.28 2.12,41.32 2.08,41.32 2.08,41.28
</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>''')
    return csv_path,kml_path


class TerritoryExperimentRunnerTests(unittest.TestCase):
    def test_real_placement_exports_validated_outputs_and_html(self):
        with TemporaryDirectory() as name:
            root=Path(name);scenario,kml=inputs(root)
            frame,report=run_experiment([2],2.,5.,scenario,kml,root/'results')
            self.assertEqual(frame.status.tolist(),['complete'])
            self.assertEqual(frame.served_rrhs.tolist(),[4])
            self.assertLessEqual(frame.max_metropolitan_rtt_us.iloc[0],20.)
            self.assertLessEqual(frame.max_surroundings_rtt_us.iloc[0],50.)
            self.assertTrue(report.is_file())
            self.assertIn('lang="en"',report.read_text())
            self.assertIn('assignment map',report.read_text())
            self.assertIn('weight 500',report.read_text())
            self.assertEqual(frame.balance_weight.tolist(),[500.])
            self.assertIn('--balance_weight 500', (report.parent/'k2_execution.log').read_text())
            self.assertFalse(list(report.parent.glob('.k*')))
            self.assertEqual(len(list((report.parent/'BBU-pool-allocation_k2_zoned_balanced').glob('*.csv'))),3)

    def test_timeout_and_failed_search_still_attempt_remaining_k_and_write_report(self):
        with TemporaryDirectory() as name:
            root=Path(name);scenario,kml=inputs(root)
            calls=[]
            def failed(command,**kwargs):
                calls.append(command)
                if len(calls)==1:
                    raise subprocess.TimeoutExpired(command,1)
                kwargs['stdout'].write('error: No feasible placement. Uncovered RRHs -> Area 1: 2, Area 2: 1.\n')
                return SimpleNamespace(returncode=2)
            with patch('test2.run_territory_experiment.subprocess.run',side_effect=failed):
                frame,report=run_experiment([2,3],2.,5.,scenario,kml,root/'results',timeout=1.)
            self.assertEqual(len(calls),2)
            self.assertEqual(frame.status.tolist(),['timeout','failed'])
            self.assertEqual(frame.uncovered_metropolitan_search.iloc[1],2)
            self.assertEqual(frame.uncovered_surroundings_search.iloc[1],1)
            self.assertTrue(report.is_file())
            self.assertNotIn('assignment map</a>',report.read_text())
            self.assertFalse(list(report.parent.glob('BBU-pool*')))


if __name__=='__main__':
    unittest.main()
