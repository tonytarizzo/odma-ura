"""Legal full-support mixtures, unchanged importance targets and exact query controls."""

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
import diagnose_pair_guided_groups as guided
from diagnose_cell_bp import belief_propagation
from diagnose_pair_soft_groups import block_log_evidence


def words(keys, dimension):
    return np.array([[(key & x).bit_count() % 2 for key in keys] for x in range(1 << dimension)], dtype=np.uint8)


class PairGuidedGroupsTests(unittest.TestCase):
    def setUp(self):
        self.keys = [1, 2, 4, 3, 5, 6, 7]
        self.fields = np.array([.6, -.3, .2, -.8, .5, .4, -.1])
        self.values = words(self.keys, 3)

    def test_reliability_representations_have_identical_legal_support(self):
        for reliability in (self.fields, -np.arange(7), np.arange(7)[::-1]):
            basis, matrix, graph = guided.systematic(self.keys, reliability)
            np.testing.assert_array_equal((self.values[:, basis] @ matrix.T) % 2, self.values)
            self.assertEqual(len(basis), 3)
            self.assertEqual(sum(len(nodes) for nodes, _ in graph.groups), 4)
            self.assertTrue(all(graph.violations(word) == 0 for word in self.values))
            for value in words([1 << j for j in range(7)], 7):
                is_codeword = any(np.array_equal(value, word) for word in self.values)
                self.assertEqual(graph.violations(value) == 0, is_codeword)

    def test_all_mixture_densities_normalize_and_exact_weights_recover_target(self):
        scores = (1 - 2 * self.values.astype(float)) @ self.fields
        exact = float(logsumexp(scores) - math.log(8))
        for mode in ('basis', 'static', 'adaptive'):
            proposals, _ = guided.build_guides(self.keys, self.fields, mode, rounds=3, inner=2)
            log_q = guided.mixture_log_probability(self.values, proposals)
            self.assertTrue(np.isfinite(log_q).all())
            self.assertAlmostEqual(float(logsumexp(log_q)), 0., places=13)
            log_weights = scores - math.log(8) - log_q
            self.assertAlmostEqual(float(logsumexp(log_q + log_weights)), exact, places=13)

    def test_sampling_is_legal_reproducible_and_uses_the_full_mixture_density(self):
        proposals, _ = guided.build_guides(self.keys, self.fields, 'adaptive', rounds=3, inner=2)
        first, meta = guided.estimate(self.keys, self.fields, proposals, 128, np.random.default_rng(55130))
        second, _ = guided.estimate(self.keys, self.fields, proposals, 128, np.random.default_rng(55130))
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        values = np.unpackbits(first['values'], axis=1, count=len(self.keys), bitorder='little')
        self.assertTrue(all(any(np.array_equal(value, word) for word in self.values) for value in values))
        np.testing.assert_allclose(first['log_q'], guided.mixture_log_probability(values, proposals), atol=1e-14)
        scores = (1 - 2 * values.astype(float)) @ self.fields
        np.testing.assert_allclose(first['log_weights'], scores - math.log(8) - first['log_q'], atol=1e-14)
        self.assertLessEqual(meta['ess'], 128 + 1e-10)
        self.assertEqual(meta['work']['density_bernoulli_evaluations'], 128 * 3 * len(proposals))

    def test_positive_reference_mass_and_marginals_match_exhaustive_values(self):
        for keys, fields in ((self.keys, self.fields), ([1, 2, 3], np.array([20., 20., -20.])),
                             ([1, 2], np.array([.8, -.7])), ([], np.empty(0))):
            reference = guided.exact_reference(keys, fields)
            if not keys:
                self.assertEqual(reference['log_evidence'], 0.)
                self.assertEqual(len(reference['marginals']), 0)
                continue
            dimension = max(key.bit_length() for key in keys)
            values = words(keys, dimension)
            scores = (1 - 2 * values.astype(float)) @ fields
            total = float(logsumexp(scores))
            self.assertAlmostEqual(reference['log_evidence'], total - dimension * math.log(2), places=12)
            np.testing.assert_allclose(reference['marginals'], np.exp(scores - total) @ values, atol=2e-14)
            primal, _ = block_log_evidence(keys, fields, 'primal')
            self.assertAlmostEqual(reference['log_evidence'], primal, places=12)

    def test_adaptation_resets_original_likelihood_and_retains_the_basis_control(self):
        original = 2 * self.fields
        with patch.object(guided, 'belief_propagation', wraps=belief_propagation) as observed:
            adaptive, meta = guided.build_guides(self.keys, self.fields, 'adaptive', rounds=4, inner=2)
        self.assertEqual(observed.call_count, 4)
        for call in observed.call_args_list:
            np.testing.assert_array_equal(call.args[1], original)
        baseline, _ = guided.build_guides(self.keys, self.fields, 'basis')
        np.testing.assert_array_equal(adaptive[0]['llr'], baseline[0]['llr'])
        np.testing.assert_array_equal(adaptive[0]['matrix'], baseline[0]['matrix'])
        self.assertEqual(meta['work']['basis_builds'], 4)
        self.assertEqual(len(adaptive), 5)

    def test_finite_proposal_cap_changes_density_without_changing_target(self):
        fields = np.array([30., -25., 20., -15., 10., .2, -.1])
        proposals, _ = guided.build_guides(self.keys, fields, 'basis', proposal_cap=4.)
        self.assertLessEqual(float(abs(proposals[0]['llr']).max()), 4.)
        arrays, _ = guided.estimate(self.keys, fields, proposals, 32, np.random.default_rng(42))
        values = np.unpackbits(arrays['values'], axis=1, count=7, bitorder='little')
        expected = (1 - 2 * values.astype(float)) @ fields - math.log(8) - arrays['log_q']
        np.testing.assert_allclose(arrays['log_weights'], expected, atol=1e-12)

    def test_invalid_guides_and_nonpositive_sample_counts_are_rejected(self):
        for mode, rounds, cap in (('unknown', 2, 12.), ('basis', 0, 12.), ('static', 2, 0.)):
            with self.assertRaises(ValueError):
                guided.build_guides(self.keys, self.fields, mode, rounds=rounds, proposal_cap=cap)
        proposals, _ = guided.build_guides(self.keys, self.fields, 'basis')
        with self.assertRaises(ValueError):
            guided.draw(proposals, 0, np.random.default_rng(0))


if __name__ == '__main__':
    unittest.main()
