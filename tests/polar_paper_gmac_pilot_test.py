"""Finite checks for the matched real GMAC benchmark and both receiver metrics."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'jobs/037_polar_tractable'))
from diagnose_paper_gmac_pilot import decision, draw_source, geometry_checks, observation, receiver, waveform_models
from baselines.odma_polar import ODMAPolarBaseline
from framework.polar_tractable import integer


class PaperGmacPilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block=ODMAPolarBaseline(11,128,982051,prefix_bits=5,code_length=32,crc_bits=8,list_size=128,max_iterations=30)
        cls.models,_,_=waveform_models(cls.block)

    def test_flat_code_and_unit_energy(self):
        checks=geometry_checks(self.models)
        self.assertGreater(checks['flat']['max_relative_resource_energy_error'],.01)
        values=np.arange(1<<11,dtype=int)
        messages=((values[:,None]>>np.arange(10,-1,-1))&1).astype(np.uint8)
        expected=self.block.encode(messages)
        observed=np.stack([self.models['flat'].waveform(int(v)) for v in values])
        np.testing.assert_array_equal(expected,observed)
        np.testing.assert_allclose(np.square(observed).sum(1),1.,atol=2e-14)

    def test_same_source_and_noise(self):
        bits,labels,z=draw_source(982887,4,11,128)
        for db in (0.,.5,1.):
            for name,m in self.models.items():
                scenario=observation(m,labels,z,db)
                np.testing.assert_allclose(scenario.y-sum((m.waveform(w) for w in labels),np.zeros(m.n)),
                    z/np.sqrt(22*10**(db/10)),atol=2e-15)
                self.assertAlmostEqual(scenario.noise_var,1/(22*10**(db/10)))
        self.assertEqual(labels,[integer(row) for row in bits])

    def test_count_versus_paper_list_membership(self):
        labels=[5,5,8,7]
        self.assertEqual(decision(labels,{5:1,7:1,10:1},4),
            dict(list_misses=1,count_misses=2,false_copies=1,foreign_ids=1,list_size=3,output_copies=3))
        self.assertEqual(decision(labels,{5:3,7:1},4),
            dict(list_misses=1,count_misses=1,false_copies=1,foreign_ids=0,list_size=2,output_copies=4))
        with self.assertRaises(ValueError):
            decision(labels,{5:5},4)

    def test_ordinary_native_and_catalogue(self):
        labels=[209,1258]
        z=np.random.default_rng(982052).standard_normal(128)
        for name,m in self.models.items():
            s=observation(m,labels,z,28.)
            direct,meta,_=receiver('native',s)
            self.assertEqual(direct,dict.fromkeys(labels,1))
            self.assertEqual(meta['accepted_in_order'],list(direct))
            if name=='flat':
                decoded,info=self.block.decode(s.y,len(labels),s.noise_var)
                self.assertEqual([integer(v) for v in decoded],meta['accepted_in_order'])
                self.assertEqual(info['polar_trials'],meta['native']['calls'])
            growth,full,_=receiver('growth',s)
            self.assertEqual(Counter(growth),Counter(labels))
            self.assertTrue(full['complete'])
            self.assertEqual(full['native']['valid_ids'],meta['native']['valid_ids'])


if __name__=='__main__':
    unittest.main()
