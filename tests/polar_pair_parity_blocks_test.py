"""Exact likelihood-defined affine blocks, native duals and complete physical pair scores."""

from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
import diagnose_pair_parity_blocks as blocks
from diagnose_pair_activation import pack, prepare, unpack
from baselines.polar import PolarCode
from framework.polar_tractable import integer
from replicate_cell_joint_search import physical_scores


class PairParityBlocksTests(unittest.TestCase):
    def test_native_duals_including_more_than_64_bits(self):
        rng = np.random.default_rng(4101)
        for dimension in (3, 17, 135):
            basis = [1 << j for j in range(dimension)]
            for _ in range(3 * dimension):
                a, b = rng.choice(dimension, 2, replace=False)
                basis[a] ^= basis[b]
            rank = min(8, dimension)
            directions = blocks.dual_directions(basis, dimension, rank)
            for i, row in enumerate(basis):
                self.assertEqual([(row & value).bit_count() % 2 for value in directions],
                                 [int(i == j) for j in range(rank)])

    def test_walsh_restriction_matches_direct_all_factor_scores_and_mass(self):
        rng = np.random.default_rng(4102)
        keys = list(range(1, 32)) + [3, 3, 17]
        fields = rng.normal(size=len(keys))
        for center in (0, 7, 31):
            states, scores = blocks.walsh_scores(keys, fields, center, [3, 6, 12], constant=2.7)
            direct = [2.7 + sum(field * (-1 if (state & key).bit_count() % 2 else 1)
                               for key, field in zip(keys, fields)) for state in states]
            np.testing.assert_allclose(scores, direct, atol=1e-13)
            self.assertAlmostEqual(float(logsumexp(scores)), float(logsumexp(direct)), places=12)
            self.assertEqual(len(set(states)), 8)

    def test_free_parities_cover_all_patterns_and_anchors_remain_fixed(self):
        keys, fields = list(range(1, 32)), np.random.default_rng(4103).normal(size=31)
        center = 11
        for mode in ('frustration', 'random'):
            directions, meta = blocks.choose_group(keys, fields, 5, center, 3, mode, 1, np.random.default_rng(4104))
            states, _ = blocks.walsh_scores(keys, fields, center, directions)
            free = [keys[j] for j in meta['free_indices']]
            anchors = [keys[j] for j in meta['basis_indices'][3:]]
            patterns = {tuple((state & key).bit_count() % 2 for key in free) for state in states}
            self.assertEqual(len(patterns), 8)
            self.assertTrue(all((state & key).bit_count() % 2 == (center & key).bit_count() % 2
                                for key in anchors for state in states))

    def test_one_free_parity_can_generate_a_dense_coordinated_change(self):
        model = dict(keys=[1, 3, 6], fields=np.array([-1., 2., 2.]), r=3, constant=0.)
        cache, meta = blocks.discover(model, {0: 3.}, 'frustration', 4105, rank=1, groups=1, width=1, rounds=1)
        self.assertEqual(cache, {0: 3., 7: 5.})
        self.assertEqual(meta['groups'][0]['directions'], [7])
        self.assertEqual(meta['groups'][0]['negative_free_rows'], 1)

    def test_restricted_scores_equal_original_polar_crc_pair_channel(self):
        code = PolarCode(6, 32, 8)
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        y = np.random.default_rng(4106).normal(size=32)
        channels = -.5 * (y[:, None] - np.array([2., 0., 0., -2.])) ** 2
        constraints = (((3, 1),), ((5, 0),))
        model = prepare(keys, 6, channels, constraints)
        directions, _ = blocks.choose_group(model['keys'], model['fields'], model['r'], 7, 3,
                                             'frustration', 0, np.random.default_rng(4107))
        states, scores = blocks.walsh_scores(model['keys'], model['fields'], 7, directions, model['constant'])
        pairs = [unpack(model, state) for state in states]
        np.testing.assert_allclose(scores, physical_scores(code, channels, pairs), atol=1e-12)
        for pair in pairs:
            self.assertTrue(all((word & key).bit_count() % 2 == rhs
                                for word, path in zip(pair, constraints) for key, rhs in path))

    def test_search_is_reproducible_deduplicates_groups_and_retains_initial_bank(self):
        model = dict(keys=[1, 2, 3], fields=np.array([.4, -.7, .1]), r=2, constant=0.)
        bank = {0: -.2}
        results = [blocks.discover(model, bank, 'random', 4108, rank=2, groups=3, rounds=2) for _ in range(2)]
        self.assertEqual(results[0][0], results[1][0])
        first, meta = results[0]
        self.assertTrue(first.keys() >= bank.keys())
        self.assertEqual(meta['work']['scored_groups'], 1)
        self.assertEqual(meta['work']['enumerated_members'], 4)
        self.assertGreater(meta['work']['duplicate_groups'], 0)
        self.assertTrue(all(b['best_score'] >= a['best_score'] for a, b in zip(meta['trace'], meta['trace'][1:])))
        json.dumps(meta, allow_nan=False)

    def test_observer_components_match_direct_multiplicity_accounting(self):
        code = PolarCode(6, 32, 8)
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        model = prepare(keys, 6, np.random.default_rng(4109).normal(size=(32, 4)), ((), ()))
        for truth, pairs in [((1, 2), [(1, 1), (1, 3)]), ((1, 2), [(2, 1)]), ((1, 1), [(1, 1)])]:
            target = Counter(truth)
            expected = max(sum(min(count, target[word]) for word, count in Counter(pair).items()) for pair in pairs)
            actual = blocks.observed_components(model, [pack(model, pair) for pair in pairs], truth, ((), ()))
            self.assertEqual(actual, expected)

    def test_dependent_basis_and_invalid_group_contract_are_rejected(self):
        with self.assertRaises(ValueError):
            blocks.dual_directions([1, 1], 2, 1)
        with self.assertRaises(ValueError):
            blocks.choose_group([1], np.array([1.]), 2, 0, 2, 'frustration', 0, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            blocks.discover(dict(keys=[1], fields=np.array([1.]), r=1), {}, 'random', 0)


if __name__ == '__main__':
    unittest.main()
