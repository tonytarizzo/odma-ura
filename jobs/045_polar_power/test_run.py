from copy import deepcopy
from importlib import import_module
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

run=import_module('jobs.045_polar_power.run')


class GridAndInputs(unittest.TestCase):
    def test_replay_partitions_the_original_design(self):
        replay = import_module('jobs.045_polar_power.replay')
        versions = {'receiver_release': 'test'}
        with patch.object(run.tin_control, 'version', return_value=versions), patch.object(run.study, 'trial') as scout, \
             patch.object(run.tin_control, 'trial') as pilot:
            for index in range(1, 17):
                replay.replay(index)
            self.assertEqual([c.args for c in scout.call_args_list],
                             [(s, replay.SCOUT_ENERGIES, 'test') for s in run.study.SCOUT])
            self.assertEqual([c.args for c in pilot.call_args_list], [(s, versions) for s in run.tin_control.SEEDS])
            for index in (0, 17):
                with self.assertRaises(ValueError):
                    replay.replay(index)

    def test_refinement_keeps_original_and_censored_anchors(self):
        def all_arms(values):
            return {p:{a:list(values) for a in run.rx.ARMS} for p in run.rx.POWERS}
        counts=all_arms([100]*len(run.COARSE))
        # 12 geometries with 20 misses each above target, 2 below, straddling 2.70--3.20.
        counts['equal']['transfer38']=[20 if db<=270 else 2 for db in run.COARSE]
        grid=run.refine([{'misses':counts}]*12,[245,515])
        self.assertTrue(set(run.COARSE).union({245,515}).issubset(grid))
        self.assertEqual([x for x in grid if 270<x<320],[280,290,300,310])
        self.assertNotIn(830,grid)
        # Include a later upward crossing rather than imposing pilot monotonicity.
        counts['equal']['transfer38'][-1]=100
        self.assertIn(1010,run.refine([{'misses':counts}]*12,[]))

    def test_pair_accepts_new_signal_only(self):
        a=dict(labels=[5],hashes=dict(positions='p',information='i',imaginary='q',real='x',amplitudes='a'))
        b=deepcopy(a)
        b['hashes'].update(real='y',amplitudes='b')
        run.verify_pair((a,b))
        for key in ('positions','information','imaginary'):
            changed=deepcopy(b)
            changed['hashes'][key]='unexpected'
            with self.assertRaises(ValueError):
                run.verify_pair((a,changed))

    def test_foreign_confirmation_is_never_adopted(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(run,'OUT',root/'new'),patch.object(run.study,'OUT',root/'original'):
                run.study.path(5000,270).parent.mkdir(parents=True)
                with self.assertRaisesRegex(ValueError,'Unexpected existing'):
                    run.legacy(5000,[270],{},'pbs')
                self.assertFalse((run.OUT/'legacy_seed'/'5000.json').exists())
