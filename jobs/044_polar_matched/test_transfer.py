"""Small exact channel checks and a complete equal-power DEC-38 reduction on a synthetic fixture."""

from collections import Counter
from importlib import import_module
from itertools import combinations_with_replacement
import unittest

import numpy as np
from scipy.special import softmax

from baselines.polar import PolarCode
from framework.polar_catalogue import run as catalogue_run
from framework.polar_conditional_serial import update
from framework.polar_full_pattern import CountBank
from framework.polar_serial_repair import SerialMoments
from framework.polar_tractable import PolarModel, PolarScenario, sparse_readout

transfer = import_module("jobs.044_polar_matched.transfer")


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.code = PolarCode(2, 8, 4)
        self.pos = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]])
        self.amps = np.broadcast_to(np.sqrt(np.array([.5, 1.5]) / 8)[:, None], self.pos.shape)
        self.m = transfer.make_model(self.code, self.pos, self.amps, 9)
        self.waves = np.stack([self.m.waveform(w) for w in range(1 << self.m.B)])

    def test_true_source_mean_energy_and_waveforms(self):
        np.testing.assert_allclose(self.m.mean, self.waves.mean(0), atol=1e-15)
        np.testing.assert_allclose((self.waves**2).sum(1), np.repeat([.5, 1.5], 4), atol=1e-15)
        self.assertRaises(ValueError, transfer.make_model, self.code, self.pos, self.amps * 1.05, 9)

    def test_tagged_chip_moments_match_full_payload_enumeration(self):
        rng = np.random.default_rng(844)
        positions = np.stack([rng.choice(18, 8, replace=False) for _ in range(4)])
        amplitudes = np.broadcast_to(np.sqrt(np.array([.5, .8, 1.2, 1.5]) / 8)[:, None], positions.shape)
        model = transfer.make_model(self.code, positions, amplitudes, 18)
        atoms = np.stack([model.waveform(w) for w in range(1 << model.B)]).reshape(4, 4, 18)
        raw, noise = rng.normal(size=18), .4
        fixed = np.asarray(model.keys, dtype=object) == 0
        moments = SerialMoments(positions, amplitudes, fixed, 18, raw, noise, 5)
        update(moments)
        weights = moments.pi.copy()
        for identified in ([], [0]):
            if identified:
                raw[positions[0]] -= model.symbols(1)[1]
                moments.identify(0)
            for p in (0, 1):
                free = np.ones(4, dtype=bool)
                free[identified + [p]] = False
                expected = []
                for j, at in enumerate(positions[p]):
                    probs = np.full(4, 1 / 4)
                    probs[free] = (free.sum() / 4) * weights[free, at % 8] / weights[free, at % 8].sum()
                    means = atoms[:, :, at].mean(1)
                    mean, second = probs @ means, probs @ np.square(atoms[:, :, at]).mean(1)
                    var = noise + (moments.h - 1) * (second - mean**2)
                    expected.append(2 * amplitudes[p, j] * (raw[at] - (moments.h - 1) * mean) / var)
                np.testing.assert_allclose(moments.llr(p), expected, atol=1e-13)

    def test_conditional_rollback_against_direct_likelihood(self):
        y = 1.9 * self.waves[5] + .04 * np.arange(9)
        s = PolarScenario(self.m, y, 2, .23)
        words = [0, 1, 5]
        action, meta = transfer._rollback_fit(s, y, {}, Counter(), [], set(words))
        states = list(combinations_with_replacement(words, 2))
        # The uniform ordered source gives two sequence orders to each unequal pair.
        weights = softmax([-.5 * np.linalg.norm(y - self.waves[a] - self.waves[b])**2 / s.noise_var
                           + np.log(1 if a == b else 2) for a, b in states])
        expected, _ = sparse_readout(states, weights, 2)
        self.assertEqual(dict(action), expected)
        self.assertEqual(meta["states"], len(states))

    def test_partial_fit_charges_each_added_packet_its_own_energy(self):
        # The residual dot exceeds the low class half-energy but lies below the old unit-energy threshold.
        y = .6 * self.waves[0]
        s = PolarScenario(self.m, y, 7, .01)
        action, meta = transfer._rollback_fit(s, y, {}, Counter(), [], {0})
        self.assertEqual(action, Counter({0: 1}))
        self.assertEqual(meta["mode"], "partial")

    def test_count_bank_actual_norms_and_outside_energy_bound(self):
        s = PolarScenario(self.m, self.waves[1], 1, .04)
        bank = CountBank(s, [0, 1, 7])
        np.testing.assert_allclose(bank.norms, [.5, .5, 1.5])
        outside = self.waves[[2, 3, 4, 5, 6]]
        np.testing.assert_allclose(bank.mean, outside.mean(0), atol=1e-15)
        self.assertLessEqual(abs(np.square(outside).sum(1).mean() - 1), 3 * .5 / (len(self.waves) - 3))
        # Transfer refuses use of the unit-energy complement approximation on this small alphabet.
        self.assertRaises(ValueError, transfer.run, s)

    def test_complete_equal_energy_reduction(self):
        rng = np.random.default_rng(39044)
        code, n = PolarCode(95, 128, 16), 640
        positions = np.stack([rng.choice(n, 128, replace=False) for _ in range(32)])
        amp = np.full(positions.shape, 1 / np.sqrt(128))
        reference, matched = PolarModel(code, positions, amp, n), transfer.make_model(code, positions, amp, n)
        words = [7 << 95 | 3, 13 << 95 | 9]
        y = sum(matched.waveform(w) for w in words) + rng.normal(0., .01, n)
        old, m0 = catalogue_run("DEC-38", PolarScenario(reference, y, 2, .0001))
        new, m1 = transfer.run(PolarScenario(matched, y, 2, .0001))
        self.assertEqual(old, Counter(words))
        self.assertEqual(new, old)
        self.assertEqual(m0["native"]["rounds"], m1["native"]["rounds"])
        self.assertEqual(m0["native"]["calls"], m1["native"]["calls"])
        self.assertEqual(m0["rollback_batches"], m1["rollback_batches"])
        self.assertEqual(m0["bank"], m1["bank"])
        self.assertEqual(m0["cancellation_action"], m1["cancellation_action"])


if __name__ == "__main__":
    unittest.main()
