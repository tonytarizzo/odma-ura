"""Independent finite checks for the restricted count decision and native SIC replay adapter."""

from collections import Counter
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs/037_polar_tractable"))
from rollback_rescue import count_action, prepare
from rollback_frames import PolarModel, PolarScenario
from baselines.polar import PolarCode


class RollbackTest(unittest.TestCase):
    def setUp(self):
        self.model = PolarModel(PolarCode(2, 8, 4, 8), np.array([range(8), range(4, 12)]), np.full((2, 8), 8**-.5), 12)

    def test_retained_action_maximizes_matching_utility_in_ordered_iid_reference(self):
        rng = np.random.default_rng(1143)
        ids, k = (0, 1, 2, 4, 5), 4
        wave = np.stack([self.model.waveform(w) for w in ids])
        ordered = np.array(list(product(range(len(ids)), repeat=k)))
        totals = np.array([np.bincount(row, minlength=len(ids)) for row in ordered])
        all_actions = np.unique(totals, axis=0)
        for _ in range(15):
            s = PolarScenario(self.model, rng.normal(0., 1., 12), k, .45)
            accepted = ids[:3]
            prep = prepare(s, accepted)
            action, meta = count_action(s, prep, accepted, ids)
            self.assertEqual(meta["mode"], "conditional")
            trusted, = set(accepted) - set(prep[3])
            counts = totals[totals[:, ids.index(trusted)] >= 1]
            logs = -np.sum((s.y-counts@wave)**2, axis=1)/(2*s.noise_var)
            weights = np.exp(logs - np.max(logs))
            weights /= weights.sum()
            # Ordered tuples automatically carry all K! / product(a!) factors, even when a trusted word repeats.
            optimal_gain = max(weights @ np.minimum(counts, a).sum(axis=1) for a in all_actions)
            decoded_gain = weights @ np.minimum(counts, [action[w] for w in ids]).sum(axis=1)
            self.assertAlmostEqual(decoded_gain, optimal_gain, places=11)

    def test_partial_action_preserves_counts_and_can_append_a_repeat(self):
        s = PolarScenario(self.model, 2 * self.model.waveform(1), 10, .1)
        prep = prepare(s, [1])
        action, meta = count_action(s, prep, [1], [])
        self.assertEqual(meta["mode"], "partial")
        self.assertEqual(action, Counter({1: 2}))

    def test_removal_ranking_is_physical(self):
        s = PolarScenario(self.model, self.model.waveform(5)+.8*self.model.waveform(1), 4, .1)
        accepted = [1, 4, 5]
        r, _, _, weak, _ = prepare(s, accepted)
        rank = sorted(accepted, key=lambda w: np.sum((r+self.model.waveform(w))**2)-r@r)
        self.assertEqual(rank[:2], weak)
