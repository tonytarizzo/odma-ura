"""Exact chip-variance and unchanged native-loop checks for the supplemental TIN model."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tin_control as t
from baselines.odma_polar import ODMAPolarBaseline
from framework.polar_tractable import PolarScenario


class TinControlTest(unittest.TestCase):
    def test_exhaustive_unequal_power(self):
        m = SimpleNamespace(n=6, positions=np.array([[0,1,3], [1,2,3], [4,1,3], [3,2,5]]),
                            amplitudes=np.array([[.1,.2,.3], [.4,.5,.6], [.7,.8,.9], [.3,.1,.4]]))
        rank = np.array([1,2,0])
        total = t.shortlist_energy(m,rank)
        for p in rank:
            for k, loc in enumerate(m.positions[p]):
                others = [m.amplitudes[q,np.flatnonzero(m.positions[q]==loc)[0]] for q in rank if q!=p and loc in m.positions[q]]
                sums = [np.dot(signs,others) for signs in product((-1,1),repeat=len(others))]
                self.assertAlmostEqual(np.var(sums),total[loc]-m.amplitudes[p,k]**2,places=14)

    def test_constant_overlap(self):
        m = SimpleNamespace(n=4, positions=np.array([[0,1],[1,2],[2,3],[3,0]]),amplitudes=np.full((4,2),.5))
        total = t.shortlist_energy(m,np.arange(4))
        np.testing.assert_array_equal(total[m.positions]-m.amplitudes**2,.25*np.ones((4,2)))

    def test_complete_equal_when_other_variance_zero(self):
        block = ODMAPolarBaseline(12,256,789,prefix_bits=3,code_length=32,crc_bits=4,list_size=128)
        pos = np.arange(256).reshape(8,32)
        m = t.transfer.make_model(block.polar,pos,np.full(pos.shape,1/np.sqrt(32)),block.n)
        y = m.waveform(845)+np.random.default_rng(16).normal(0.,.05,256)
        s = PolarScenario(m,y,1,.05**2)
        imag = np.random.default_rng(45).normal(0.,.05,256)
        baseline, meta = t.physical.native(s,imag)
        self.assertEqual(baseline, {845:1})
        self.assertEqual((baseline,meta),t.shortlist_native(s,imag))


if __name__=='__main__':
    unittest.main()
