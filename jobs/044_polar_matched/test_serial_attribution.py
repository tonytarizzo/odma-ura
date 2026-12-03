"""Known shortlist power and signed cancellation, including two coincident supports."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import serial_attribution as sa
from baselines.polar import PolarCode
from framework.polar_tractable import PolarScenario


class SerialShortlistTest(unittest.TestCase):
    def test_occupancy_before_and_after_removing_coincident_pattern(self):
        m = SimpleNamespace(n=8,positions=np.array([[0,1],[0,1],[1,2],[3,4]]))
        powers, classes = np.array([.64,.92,1.44]),np.array([0,1,2,0])
        order = np.array([2,1,3,0])
        shortlist = sa.Shortlist(m,order,classes,powers)
        live = set(order)
        for removed in (None,0,2,3):
            if removed is not None:
                shortlist.remove(removed)
                live.remove(removed)
            self.assertTrue((shortlist.counts>=0).all())
            for p in live:
                exact = [sum(powers[classes[q]] for q in live-{p} if t in m.positions[q]) for t in m.positions[p]]
                np.testing.assert_allclose(shortlist.others(p),exact,rtol=0.,atol=5e-16)

    def test_same_prefix_two_payloads_require_two_rounds(self):
        pos = np.arange(32).reshape(4,8)
        amps = np.full(pos.shape,1/np.sqrt(8))
        m = sa.transfer.make_model(PolarCode(2,8,4,128),pos,amps,32)
        s = PolarScenario(m,m.waveform(0)+m.waveform(1),2,.01)
        llrs = []
        def accept(llr):
            llrs.append(llr.copy())
            payloads = {1:[[0,0]],5:[[0,1]]}.get(len(llrs),[])
            return np.array(payloads,dtype=np.uint8).reshape(-1,2),[]
        with patch.object(sa.RepetitionPolarCode,'decode_list',side_effect=accept):
            action,trace = sa.native(s,np.zeros(32))
        self.assertEqual(action,{0:1,1:1})
        self.assertEqual(trace,dict(calls=5,rounds=[1,1]))
        np.testing.assert_allclose(llrs[0],2*amps[0]*s.y[pos[0]]/.01)
        np.testing.assert_allclose(llrs[4],2*amps[0]*m.waveform(1)[pos[0]]/.01)

    def test_forced_collision_updates_signed_residual(self):
        pos = np.array([np.arange(8),np.arange(8),np.arange(8,16),np.arange(16,24)])
        energies = np.array([.8,1.2,.8,1.2])
        amps = np.broadcast_to(np.sqrt(energies/8)[:,None],pos.shape)
        m = sa.transfer.make_model(PolarCode(2,8,4,128),pos,amps,24)
        s = PolarScenario(m,m.waveform(0)+m.waveform(4),2,.01)
        y = s.y.copy()
        llrs = []
        def accept(llr):
            llrs.append(llr.copy())
            return np.zeros((1,2),dtype=np.uint8),[0.]
        with patch.object(sa.RepetitionPolarCode,'decode_list',side_effect=accept):
            action,trace = sa.native(s,np.zeros(24))
        self.assertEqual(action,{0:1,4:1})
        self.assertEqual(trace,dict(calls=2,rounds=[2]))
        np.testing.assert_allclose(llrs[0],2*amps[0]*y[pos[0]]/(.01+amps[1]**2))
        np.testing.assert_allclose(llrs[1],2*amps[1]*(y[pos[1]]-amps[0])/.01)
        np.testing.assert_array_equal(s.y,y)


if __name__=='__main__':
    unittest.main()
