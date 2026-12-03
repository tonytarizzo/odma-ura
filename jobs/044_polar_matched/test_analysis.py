"""Synthetic regression panels for paired, grid-aware and partially identified energy comparisons."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

an = import_module('jobs.044_polar_matched.analyze')


def panel():
    losses = np.array([[25,25,20],[13,13,8],[6,6,4]])
    losses = np.broadcast_to(losses, (12,3,3)).copy()
    data = {key: np.zeros_like(losses) for key in (*an.METRICS, 'native_calls', 'rollback_scl512', 'continuation_scl128',
                                                   'terminal_scl4096')}
    data['list_misses'], data['count_misses'] = losses, losses.copy()
    data['time'] = np.broadcast_to(np.array([3., 2., 1.]), losses.shape).copy()
    data['sent_by_class'] = np.broadcast_to([84,83,83], (*losses.shape,3))
    data['missed_by_class'] = np.zeros((*losses.shape,3), dtype=int)
    data['missed_by_class'][...,0] = losses
    return data


class AnalysisTest(unittest.TestCase):
    def test_paired_decisions(self):
        report = an.analyze([250,270,290], panel(), draws=100)
        self.assertTrue(report['decision']['native_calibrated'])
        self.assertTrue(report['decision']['competitive_energy'])
        self.assertTrue(report['decision']['cost_only'])
        self.assertFalse(report['decision']['point_saving_above_0p10_db_against_both'])
        contrast = report['list_crossings']['gains']['complex_native_minus_transfer38']
        self.assertAlmostEqual(contrast['db_saved_by_second'],(2.7+.2*.5/7)-(2.5+.2*7.5/12))
        np.testing.assert_allclose(contrast['paired_95_db'],[contrast['db_saved_by_second']]*2)
        np.testing.assert_allclose(contrast['grid_aware_paired_95_db'],[0.,.4],atol=1e-12)
        self.assertEqual(report['cells']['270']['transfer38']['list_misses_by_class'],[96,0,0])
        self.assertEqual(report['cells']['270']['real_native']['severe_frames'],0)
        self.assertEqual(report['charged_time_ratios_transfer_over_control_at_2p70_db']['real_native']['paired_95'],[.5,.5])

    def test_ambiguous_and_open_are_not_dropped(self):
        data = panel()
        data['list_misses'][:,1,0] = 1
        data['list_misses'][:,2,0] = 20
        data['list_misses'][:,:,1] = 250
        data['list_misses'][:,:,2] = 0
        r = an.analyze([250,270,290], data, draws=25)
        t = r['list_crossings']['thresholds']
        self.assertEqual(t['complex_native']['bootstrap_status'], {'ambiguous':25})
        self.assertEqual(t['complex_native']['bootstrap_95_db'], [None,None])
        self.assertEqual(t['real_native']['grid_aware_95_db'], [2.9,None])
        self.assertEqual(t['transfer38']['bootstrap_95_db'], [None,2.5])
        g = r['list_crossings']['gains']['real_native_minus_transfer38']
        self.assertIsNone(g['db_saved_by_second'])
        self.assertAlmostEqual(g['paired_95_db'][0],.4)
        self.assertIsNone(g['paired_95_db'][1])
        self.assertFalse(r['decision']['competitive_energy'])
        self.assertEqual(r['cells']['270']['real_native']['severe_frames'],12)

    def test_replay_and_corruption(self):
        from physical import geometry, frame
        seed, db = 43, 270
        m = geometry(seed)
        s, imag, labels = frame(m, seed, db/100)
        groups = [5462,5461,5461]
        row = dict(seed=seed, db=db, release='test', labels=labels, groups=groups, geometry_seconds=1., arms={},
                   hashes={k:an.study.digest(x) for k,x in [('real',s.y),('imaginary',imag),('positions',m.positions),
                                                             ('amplitudes',m.amplitudes),('information',m.code.information)]})
        for arm in an.ARMS:
            row['arms'][arm] = dict(action=[], metrics=an.study.summary(labels, [], np.repeat(np.arange(3), groups)),
                                    seconds=.1, native_calls=4, rounds=[0])
        row['arms']['transfer38'].update(rollback_scl512=32, continuation_scl128=11, terminal_queries=4, rate_challenge=True)
        with TemporaryDirectory() as tmp, patch.object(an.study, 'OUT', Path(tmp)):
            path = an.study.path(seed, db)
            an.study.save(path,row)
            d = an.read_panel([seed],[db],'test')
            self.assertEqual(d['terminal_scl4096'][0,0,2],5)
            self.assertEqual(d['list_misses'][0,0,1],250)
            row['hashes']['imaginary'] = row['hashes']['real']
            path.unlink()
            an.study.save(path,row)
            with self.assertRaisesRegex(ValueError,'observation'):
                an.verified(seed,db,'test',m)

    def test_resampling_keeps_whole_geometry(self):
        data = panel()
        # Controls are identical on every geometry, with heterogeneous thresholds.
        data['list_misses'][:6,1,:2] = 20
        data['list_misses'][6:,1,:2] = 3
        r = an.analyze([250,270,290], data, draws=200)['list_crossings']
        self.assertEqual(r['gains']['complex_native_minus_real_native']['paired_95_db'],[0.,0.])
        lo, hi = r['thresholds']['complex_native']['bootstrap_95_db']
        self.assertLess(lo,hi)


if __name__=='__main__':
    unittest.main()
