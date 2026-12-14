"""Affine search geometry, local normalization, proposal correction and exact small controls."""

from itertools import combinations, permutations
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
import diagnose_pair_flat_search as flats
from diagnose_pair_guided_groups import build_guides, mixture_log_probability, systematic


class PairFlatSearchTests(unittest.TestCase):
    def test_affine_canonicalization_is_independent_of_generators_and_center(self):
        expected = {5 ^ x ^ y for x in (0, 3) for y in (0, 6)}
        for directions in permutations((3, 6, 5)):
            key = flats.affine_key(5, directions)
            self.assertEqual(set(flats.members(key)), expected)
            self.assertEqual(key, flats.affine_key(0, (3, 6)))
        large = flats.affine_key(1 << 100, (1 << 99, 1 << 97))
        self.assertEqual(len(flats.members(large)), 4)
        self.assertEqual(len(large[1]), 2)

    def test_local_character_scores_match_independent_binary_evaluation(self):
        keys, fields = [1, 2, 3, 4, 5, 7], np.array([.2, -.7, .1, .4, .8, -.3])
        basis, matrix, _ = systematic(keys, fields)
        scorer = flats.LocalScores(matrix, fields, {})
        values = flats.values_for(range(8), matrix)
        for state, value in enumerate(values):
            self.assertEqual(flats.point_ids(value[None], basis), [state])
            self.assertAlmostEqual(scorer([state])[0], sum(float(t) * (-1 if bit else 1)
                                                         for t, bit in zip(fields, value)), places=13)
        scorer(list(range(8)))
        self.assertEqual(scorer.work['new_target_scores'], 8)

    def test_wide_beam_matches_exhaustive_direction_subset_flats(self):
        matrix, fields = np.eye(4, dtype=np.uint8), np.array([.8, .6, .4, .2])
        bank = {x: float(((1 - 2 * flats.values_for([x], matrix).astype(float)) @ fields)[0]) for x in (0, 1, 2, 4, 8)}
        fit, cache = flats.search(bank, matrix, fields, rank=2, pool_size=4, width=100)
        actual = {(f['offset'], tuple(f['basis'])) for f in fit['flats']}
        expected = {flats.affine_key(0, directions) for directions in combinations((1, 2, 4, 8), 2)}
        self.assertEqual(actual, expected)
        self.assertEqual(fit['union'], sorted({x for key in expected for x in flats.members(key)}))
        self.assertEqual(fit['work']['new_target_scores'], 6)
        self.assertEqual(len(cache), 11)
        self.assertAlmostEqual(fit['log_local_mass'], float(logsumexp([cache[x] for x in fit['union']])), places=13)

    def test_affine_completion_discovers_unsampled_high_weight_point(self):
        matrix = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.uint8)
        fields = np.array([-1., -1., 1.])
        bank = {0: -1., 1: -1., 2: -1.}
        for mode in ('greedy', 'beam'):
            fit, cache = flats.search(bank, matrix, fields, mode, rank=8)
            self.assertEqual(fit['rank'], 2)
            self.assertEqual(fit['union'], [0, 1, 2, 3])
            self.assertEqual(cache[3], 3.)
            self.assertEqual(fit['work']['new_target_scores'], 1)

    def test_defensive_density_normalization_importance_identity_and_second_moment(self):
        keys, fields = [1, 2, 3], np.array([.5, -.3, .8])
        proposals, _ = build_guides(keys, fields, 'adaptive', rounds=2, inner=2)
        basis, matrix, _ = systematic(keys, fields)
        states = list(range(4)); values = flats.values_for(states, matrix)
        scores = (1 - 2 * values.astype(float)) @ fields
        log_p = scores - logsumexp(scores)
        original = mixture_log_probability(values, proposals)
        local = {0: scores[0], 3: scores[3]}
        mixture = flats.corrected_log_probability(states, values, proposals, local)
        self.assertTrue(np.isfinite(mixture).all())
        self.assertAlmostEqual(float(logsumexp(mixture)), 0., places=13)
        expected = .5 * np.exp(original)
        expected[[0, 3]] += .5 * np.exp(scores[[0, 3]] - logsumexp(scores[[0, 3]]))
        np.testing.assert_allclose(np.exp(mixture), expected, atol=1e-14)
        weights = scores - math.log(4) - mixture
        self.assertAlmostEqual(float(logsumexp(mixture + weights)), float(logsumexp(scores) - math.log(4)), places=13)
        self.assertLessEqual(float(logsumexp(2 * log_p - mixture)), float(logsumexp(2 * log_p - original)) + math.log(2))

    def test_saved_proposal_reconstruction_and_fresh_sampling_are_reproducible(self):
        keys, fields = [1, 2, 3, 4, 5, 6, 7], np.array([.4, -.7, .1, .5, .2, -.3, .6])
        original, _ = build_guides(keys, fields, 'adaptive', rounds=3, inner=2)
        restored = flats.restore_proposals(keys, [dict(basis=p['basis'], llr=p['llr'].tolist()) for p in original])
        for first, second in zip(original, restored):
            np.testing.assert_array_equal(first['matrix'], second['matrix'])
            np.testing.assert_array_equal(first['llr'], second['llr'])
        basis, matrix, _ = systematic(keys, fields)
        local_scores = (1 - 2 * flats.values_for([0, 1], matrix).astype(float)) @ fields
        results = [flats.fresh_estimate(restored, basis, matrix, fields, dict(zip([0, 1], local_scores)),
                                       128, np.random.default_rng(71)) for _ in range(2)]
        self.assertEqual(results[0]['log_evidence'], results[1]['log_evidence'])
        self.assertEqual(results[0]['marginals'], results[1]['marginals'])
        self.assertEqual(results[0]['work']['target_scores'], 128)

    def test_degenerate_source_and_invalid_controls(self):
        fit, cache = flats.search({2: 0.}, np.eye(2, dtype=np.uint8), np.zeros(2))
        self.assertEqual(fit['union'], [2])
        self.assertEqual(fit['rank'], 0)
        self.assertEqual(fit['work']['new_target_scores'], 0)
        self.assertEqual(cache, {2: 0.})
        with self.assertRaises(ValueError):
            flats.search({}, np.eye(2, dtype=np.uint8), np.zeros(2))
        with self.assertRaises(ValueError):
            flats.values_for([4], np.eye(2, dtype=np.uint8))


if __name__ == '__main__':
    unittest.main()
