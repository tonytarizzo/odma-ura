"""Check nested native/rollback endpoints and paired inference on finite fixtures."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
import diagnose_energy_balance_confirmation as study


class EnergyBalanceConfirmationTest(unittest.TestCase):
    def test_endpoints(self):
        p = study.pilot
        block = p.ODMAPolarBaseline(11,128,982063,prefix_bits=5,code_length=32,crc_bits=8,list_size=128,max_iterations=30)
        models,_,_ = p.waveform_models(block)
        labels = [209,1258]
        z = np.random.default_rng(982064).standard_normal(128)
        for model in models.values():
            sc = p.observation(model,labels,z,28.)
            actions,times,evidence,meta = study.nested_endpoints(sc)
            self.assertEqual(Counter(labels),actions['growth'])
            self.assertTrue(study.standalone_checks(sc,actions,evidence,meta['rollback_batches'])['passed'])
            self.assertLess(times['native'],times['rollback'])
            self.assertLess(times['rollback'],times['growth'])

    def test_paired_stats(self):
        margins = dict(native=[0]*8,rollback=[-1]*8,growth=[2]*7+[0])
        result = study.infer(margins)
        self.assertEqual(result['native']['holm_sign_p'],1.)
        self.assertEqual(result['native']['ties'],8)
        self.assertEqual(result['rollback']['bootstrap_95_points'],[-1.,-1.])
        self.assertEqual(result['rollback']['exact_two_sided_sign_p'],2/256)
        self.assertEqual(result['rollback']['holm_sign_p'],6/256)
        self.assertEqual(result['growth']['holm_sign_p'],4/128)
        self.assertEqual(result['growth']['total_saved'],14)
        self.assertEqual(result['growth']['leave_one_frame_out_mean_range'],[12/7,2.])


if __name__=='__main__':
    unittest.main()
