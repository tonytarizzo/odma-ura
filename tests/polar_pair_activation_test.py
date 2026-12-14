"""Exact affine sampling, physical targets and corrected auxiliary-kernel checks."""

from collections import Counter
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_pair_activation import activation_scale, chain, characters, kernel_draw, pack, prepare, unpack


class FixedBits:
    def __init__(self, value):
        self.value = value

    def integers(self, low, high, size):
        return bits(self.value, size)


class PairActivationTests(unittest.TestCase):
    def setUp(self):
        self.code = PolarCode(4, 16, 4)
        self.keys = [integer(row) for row in self.code.encode(np.eye(4, dtype=np.uint8)).T]
        self.channels = np.random.default_rng(6641).normal(size=(16, 4))
        self.constraints = (((9, 1),), ((9, 0), (6, 1)))
        self.model = prepare(self.keys, 4, self.channels, self.constraints)

    def test_conditioned_characters_and_coordinate_bijection_equal_every_physical_score(self):
        pairs = []
        for value in range(1 << self.model['r']):
            pair = unpack(self.model, value)
            pairs.append(pair)
            self.assertEqual(pack(self.model, pair), value)
            coded = self.code.encode(np.array([bits(word, 4) for word in pair]))
            physical = self.channels[np.arange(16), 2 * coded[0] + coded[1]].sum()
            expanded = self.model['constant'] + characters(self.model, value) @ self.model['fields']
            self.assertAlmostEqual(physical, expanded, places=12)
        expected = [pair for pair in itertools.product(range(16), repeat=2)
            if all(all((word & key).bit_count() % 2 == rhs for key, rhs in path)
                   for word, path in zip(pair, self.constraints))]
        self.assertEqual(sorted(pairs), expected)

    def test_free_bit_draw_is_uniform_on_the_exact_nullspace(self):
        for equations in ([], [3, 5, 6], [8, 4, 2, 1], [15, 12, 10]):
            counts = Counter(kernel_draw(equations, 4, FixedBits(value))[0] for value in range(16))
            legal = [value for value in range(16) if all((key & value).bit_count() % 2 == 0 for key in equations)]
            self.assertEqual(sorted(counts), legal)
            self.assertEqual(set(counts.values()), {16 // len(legal)})

    def test_observation_fixed_scale_bounds_activation_for_every_state(self):
        alpha = activation_scale(self.model['fields'], self.model['r'])
        upper = -np.expm1(-2 * alpha * abs(self.model['fields']))
        self.assertGreater(alpha, 0.)
        self.assertLess(alpha, 1.)
        self.assertAlmostEqual(upper.sum(), self.model['r'] / 2, places=11)
        for value in range(1 << self.model['r']):
            expected = upper[characters(self.model, value) == np.sign(self.model['fields'])].sum()
            self.assertLessEqual(expected, self.model['r'] / 2 + 1e-11)
        self.assertEqual(activation_scale(np.zeros(5), 3), 1.)

    def test_exact_small_transition_obeys_tempered_and_corrected_detailed_balance(self):
        keys, fields = [1, 2, 3, 5, 7], np.array([.3, -.7, .4, 1., -.2])
        signs = np.array([[1 - 2 * ((value & key).bit_count() % 2) for key in keys] for value in range(8)])
        scores = signs @ fields
        target = np.exp(scores - logsumexp(scores))
        alpha = activation_scale(fields, 3)
        tempered = np.exp(alpha * scores - logsumexp(alpha * scores))
        proposal = np.zeros((8, 8))
        for x in range(8):
            probability = np.where(signs[x] == np.sign(fields), -np.expm1(-2 * alpha * abs(fields)), 0.)
            for selected in itertools.product((0, 1), repeat=5):
                selected = np.array(selected, dtype=bool)
                mass = np.prod(np.where(selected, probability, 1 - probability))
                valid = np.all(signs[:, selected] == np.sign(fields[selected]), axis=1)
                if mass:
                    proposal[x, valid] += mass / valid.sum()
        np.testing.assert_allclose(tempered[:, None] * proposal, tempered[None, :] * proposal.T, atol=3e-15)
        corrected = proposal * np.exp(np.minimum(0., (1 - alpha) * (scores[None, :] - scores[:, None])))
        corrected[np.diag_indices(8)] += 1 - corrected.sum(1)
        np.testing.assert_allclose(corrected.sum(1), 1., atol=3e-15)
        np.testing.assert_allclose(target[:, None] * corrected, target[None, :] * corrected.T, atol=3e-15)
        self.assertGreater(np.max(abs(target @ proposal - target)), .01)

    def test_fixed_source_and_constant_likelihood_need_no_free_variables(self):
        fixed = tuple((1 << j, (11 >> j) & 1) for j in range(4))
        model = prepare(self.keys, 4, self.channels, (fixed, fixed))
        self.assertEqual(model['r'], 0)
        self.assertEqual(len(model['keys']), 0)
        records, occupation, meta = chain(model, 0, 1., 8, np.random.default_rng(54))
        self.assertEqual(occupation, {0:8})
        self.assertEqual(meta['changed'], 0)
        self.assertTrue(all(row['nullity'] == 0 for row in records))
        self.assertEqual(unpack(model, 0), (11, 11))

    def test_bounded_chain_stays_legal_and_records_actual_not_self_moves(self):
        alpha = activation_scale(self.model['fields'], self.model['r'])
        records, occupation, meta = chain(self.model, 0, alpha, 64, np.random.default_rng(6632))
        self.assertEqual(sum(occupation.values()), 64)
        self.assertEqual(meta['changed'], sum(row['accepted'] and row['before'] != row['proposal'] for row in records))
        self.assertEqual(meta['work']['character_evaluations'], 65 * len(self.model['keys']))
        for row in records:
            pair = unpack(self.model, row['proposal'])
            self.assertTrue(all(all((w & k).bit_count() % 2 == rhs for k, rhs in path)
                                for w, path in zip(pair, self.constraints)))
        self.assertGreater(meta['changed'], 0)

    def test_invalid_channel_and_chain_requests_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare(self.keys, 4, np.full((16, 4), np.nan), self.constraints)
        for initial, alpha, steps in ((-1, .2, 1), (0, 0., 1), (0, 1.1, 1), (0, 1., 0)):
            with self.assertRaises(ValueError):
                chain(self.model, initial, alpha, steps, np.random.default_rng(0))


if __name__ == '__main__':
    unittest.main()
