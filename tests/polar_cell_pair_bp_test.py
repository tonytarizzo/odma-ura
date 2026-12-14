"""Exact finite factor checks and physical-code tests for four-state pair guidance."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, independent, integer
from diagnose_cell_pair_bp import PairGraph, factor_messages, guided_pairs, pair_bp, pair_graph, paired_affine_moments, xor_convolution
from diagnose_cell_pair_mix import recombine


class PairBPTests(unittest.TestCase):
    def test_masked_parity_messages_match_independent_enumeration(self):
        incoming = np.random.default_rng(6104).normal(size=(4, 3, 4))
        masks, rhs = np.array([3, 3, 2, 1]), np.array([0, 3, 2, 0])
        actual = np.exp(factor_messages(incoming, masks, rhs))
        for group in range(4):
            for target in range(3):
                mass = np.zeros(4)
                for values in itertools.product(range(4), repeat=3):
                    if ((values[0] ^ values[1] ^ values[2]) & masks[group]) != rhs[group]:
                        continue
                    weight = np.exp(sum(incoming[group, j, v] for j, v in enumerate(values) if j != target))
                    mass[values[target]] += weight
                np.testing.assert_allclose(actual[group, target], mass / mass.sum(), atol=1e-12, rtol=0)

    def test_four_state_messages_preserve_dependence_missing_from_binary_marginals(self):
        probability = np.array([.45, .05, .05, .45])
        actual = xor_convolution(probability, probability)
        np.testing.assert_allclose(actual, [.41, .09, .09, .41], atol=1e-14)
        np.testing.assert_allclose(probability.reshape(2, 2).sum(0), [.5, .5])
        np.testing.assert_allclose(probability.reshape(2, 2).sum(1), [.5, .5])
        self.assertGreater(np.linalg.norm(actual - .25), .3)

    def test_pair_tree_matches_exact_four_state_marginals(self):
        graph = PairGraph.build(5, (((0, 1, 2), 3, 0), ((2, 3, 4), 2, 2)))
        prior = np.random.default_rng(6115).normal(size=(5, 4))
        words = np.array([v for v in itertools.product(range(4), repeat=5) if graph.violations(np.array(v)) == 0])
        logs = prior[np.arange(5)[None], words].sum(1)
        weights = np.exp(logs - logsumexp(logs))
        exact = np.array([[weights[words[:, j] == v].sum() for v in range(4)] for j in range(5)])
        snapshots, meta = pair_bp(graph, prior, iterations=6, checkpoints=(6,), damping=1.)
        np.testing.assert_allclose(np.exp(snapshots[6]['log_belief']), exact, atol=1e-11, rtol=0)
        self.assertFalse(meta['exact_on_loopy_graph'])

    def test_paired_circuit_preserves_both_codes_and_affine_constraints(self):
        code = PolarCode(4, 16, 4); constraints = (((9, 1), (6, 0)), ((9, 0), (3, 1)))
        graph, symbols, operations = pair_graph(code, constraints)
        for first, second in itertools.product(range(16), repeat=2):
            payloads = np.stack((bits(first, 4), bits(second, 4)))
            values = np.zeros(graph.variables, dtype=np.uint8); values[:4] = (payloads[0] << 1) | payloads[1]
            for a, b, c in operations:
                values[c] = values[a] ^ values[b]
            actual = np.where(symbols >= 0, values[np.maximum(symbols, 0)], 0)
            coded = code.encode(payloads)
            np.testing.assert_array_equal(actual, (coded[0] << 1) | coded[1])
            legal = all((v & q).bit_count() % 2 == r for v, path in zip((first, second), constraints) for q, r in path)
            self.assertEqual(graph.violations(values) == 0, legal)

    def test_guided_list_exhausts_tiny_cells_and_preserves_repeats(self):
        code = PolarCode(3, 8, 4); constraints = (((3, 1),), ((3, 1),))
        channels = np.random.default_rng(6138).normal(size=(8, 4))
        pairs, meta = guided_pairs(code, channels, constraints, width=64, iterations=4, checkpoints=(2, 4))
        legal = [v for v in range(8) if (v & 3).bit_count() % 2 == 1]
        self.assertEqual(set(tuple(map(integer, pair)) for pair in pairs), set(itertools.product(legal, repeat=2)))
        self.assertFalse(meta['physical_mass_from_beliefs'])

    def test_large_physical_repeated_pair_execution_without_alphabet(self):
        code = PolarCode(87, 512, 16)
        payload = np.random.default_rng(6157).integers(0, 2, 87, dtype=np.uint8)
        word = integer(payload); rhs = (word & 19).bit_count() % 2
        residual = 2 * (1 - 2 * code.encode(payload).astype(int))
        channels = -(residual[:, None] - np.array([2., 0., 0., -2.])) ** 2 / .2
        pairs, _ = guided_pairs(code, channels, (((19, rhs),), ((19, rhs),)), width=4, iterations=5, checkpoints=(5,))
        self.assertIn((word, word), [tuple(map(integer, pair)) for pair in pairs])

    def test_recombination_retains_pairs_adds_crosses_and_handles_exchange_symmetry(self):
        original = [(1, 5), (2, 6)]
        mixed = set(recombine(original, [3], [7]))
        self.assertTrue(set(original) <= mixed)
        self.assertIn((3, 5), mixed); self.assertIn((2, 7), mixed); self.assertIn((3, 7), mixed)
        same = recombine([(1, 2), (2, 2)], [3], [3], same_cell=True)
        self.assertEqual(set(same), {(b, a) for a, b in same})
        self.assertIn((2, 2), same); self.assertIn((3, 3), same)

    def test_cross_user_affine_moments_match_all_small_ordered_pairs(self):
        code = PolarCode(4, 16, 4); amplitudes = np.linspace(.1, .4, 16)
        equations = ((9 << 4, 1), (3, 0), ((6 << 4) | 6, 1))
        words = [v for v in range(256) if all((v & q).bit_count() % 2 == rhs for q, rhs in equations)]
        pairs = np.array([[bits(v >> 4, 4), bits(v & 15, 4)] for v in words])
        signals = amplitudes * (1 - 2 * code.encode(pairs).astype(int)).sum(1)
        mean, variance, meta = paired_affine_moments(code, amplitudes, equations)
        np.testing.assert_allclose(mean, signals.mean(0), atol=1e-14)
        np.testing.assert_allclose(variance, signals.var(0), atol=1e-14)
        self.assertEqual(len(words), 1 << meta['free_bits'])

    def test_difference_parity_exposes_cancellation_without_individual_means(self):
        code = PolarCode(87, 512, 16); amplitudes = np.full(512, 1 / np.sqrt(512))
        keys = [integer(row) for row in code.encode(np.eye(87, dtype=np.uint8)).T]
        j = next(j for j, key in enumerate(keys) if key)
        cross = (keys[j] << 87) | keys[j]
        mean, variance, base = paired_affine_moments(code, amplitudes)
        self.assertAlmostEqual(variance[j], 2 * amplitudes[j] ** 2)
        for rhs in (0, 1):
            mu, var, meta = paired_affine_moments(code, amplitudes, ((cross, rhs),))
            self.assertAlmostEqual(mu[j], 0.)
            self.assertAlmostEqual(var[j], (4 if rhs == 0 else 0) * amplitudes[j] ** 2)
            self.assertEqual(meta['free_bits'], base['free_bits'] - 1)

    def test_noiseless_sum_fiber_rank_matches_exhaustive_pair_multiplicity(self):
        code = PolarCode(3, 8, 4); constraints = (((3, 1),), ((5, 0),))
        keys = [integer(row) for row in code.encode(np.eye(3, dtype=np.uint8)).T]
        groups = {}
        for u, v in itertools.product(range(8), repeat=2):
            if not all((word & q).bit_count() % 2 == rhs for word, path in zip((u, v), constraints) for q, rhs in path):
                continue
            coded = code.encode(np.stack((bits(u, 3), bits(v, 3))))
            signature = tuple((1 - 2 * coded.astype(int)).sum(0))
            groups.setdefault(signature, []).append((u, v))
        for signature, pairs in groups.items():
            pivots = {}
            for q in [*(q for path in constraints for q, _ in path), *(g for g, value in zip(keys, signature) if value)]:
                independent(q, pivots)
            self.assertEqual(len(pairs), 1 << (3 - len(pivots)))


if __name__ == '__main__':
    unittest.main()
