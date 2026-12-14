"""Held-chip mean/variance and complete repeated-message/repeated-pattern decoding."""
from collections import Counter
import itertools
import unittest

import numpy as np

from framework.polar_catalogue import REGISTRY, run as registered
from framework.polar_decoders import REGISTRY as HISTORICAL, run as historical
from framework.polar_held_interference import HeldResourceMoments
from framework.polar_rate_challenge import run as rate_challenge
from framework.polar_terminal_scan import run as terminal_scan
from framework.polar_two_raw import run as two_raw
from framework.polar_tractable import PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


class HeldInterferenceTest(unittest.TestCase):
    def test_tagged_sign_moments_include_repeated_placements(self):
        positions = np.array([[0,1,4,5], [1,2,4,6], [0,3,5,7], [3,4,5,7]])
        amplitudes = np.arange(1,17,dtype=float).reshape(4,4)/15
        constant = np.array([True,False,False,False])
        raw = np.linspace(-.9,.7,8)
        estimate = HeldResourceMoments(positions,amplitudes,constant,8,raw,.3,3)
        perturbed = raw.copy()
        perturbed[0] += 1.
        alternative = HeldResourceMoments(positions,amplitudes,constant,8,perturbed,.3,3)
        np.testing.assert_allclose(estimate.pi[:,0],alternative.pi[:,0],rtol=1e-12,atol=1e-12)
        for p, row in enumerate(positions):
            expected = []
            for j,i in enumerate(row):
                probability = estimate.pi[:,i%8].copy()
                probability[p] = 0
                probability *= .75/probability.sum()
                probability[p] = .25
                atoms = []
                for q, prob in enumerate(probability):
                    hit = np.flatnonzero(positions[q]==i)
                    if not hit.size:
                        atoms.append((0.,prob))
                    elif constant[hit[0]]:
                        atoms.append((amplitudes[q,hit[0]],prob))
                    else:
                        atoms.extend((sign*amplitudes[q,hit[0]],prob/2) for sign in (-1,1))
                total = [(x+y,px*py) for (x,px),(y,py) in itertools.product(atoms,repeat=2)]
                mean = sum(x*px for x,px in total)
                variance = .3 + sum((x-mean)**2*px for x,px in total)
                expected.append(2*amplitudes[p,j]*(raw[i]-mean)/variance)
            np.testing.assert_allclose(estimate.llr(p),expected,atol=1e-12)

    def test_native_and_final_count_with_duplicate_word_and_shared_pattern(self):
        s,_ = smoke_scenario()
        truth = Counter({209:2,210:1,1258:1})
        self.assertEqual(s.model.split(209)[0],s.model.split(210)[0])
        y = sum((c*s.model.waveform(w) for w,c in truth.items()),np.zeros(s.model.n))
        scenario = PolarScenario(s.model,y,truth.total(),s.noise_var)
        original = y.copy()
        counts,meta = registered("DEC-36",scenario)
        self.assertTrue(meta['complete'])
        self.assertEqual(meta['catalogue_id'],"DEC-36")
        self.assertGreater(meta['native']['held_rounds'],0)
        self.assertEqual(counts,dict(truth))
        np.testing.assert_array_equal(y,original)

    def test_catalogue_forwards_existing_decoders_to_the_frozen_registry(self):
        s,_ = smoke_scenario()
        self.assertTrue(all(REGISTRY[k] is v for k,v in HISTORICAL.items()))
        baseline,_ = historical("DEC-35", s)
        replay,_ = registered("DEC-35", s)
        self.assertEqual(baseline,replay)

    def test_explicit_terminal_policies_have_fixed_count_growth_prefix(self):
        s,_ = smoke_scenario()
        for name,receiver in [('scan',terminal_scan),('two_raw',two_raw)]:
            expected,_ = receiver(s)
            counts,meta = registered("DEC-35",s,terminal_policy=name)
            self.assertEqual(counts,expected)
            self.assertEqual(meta["catalogue_id"],"DEC-35")
        with self.assertRaises(ValueError):
            registered("DEC-35",s,terminal_policy="scan",memoize=False)

    def test_registered_rate_challenge_matches_its_standalone_receiver(self):
        s,_ = smoke_scenario()
        expected,_ = rate_challenge(s)
        counts,meta = registered("DEC-37",s)
        self.assertEqual(counts,expected)
        self.assertEqual(meta["catalogue_id"],"DEC-37")


if __name__=='__main__':
    unittest.main()
