"""Exact source, channel and local-factor checks for paired parity coordinates."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_pair_amplitude_large import build_train
from diagnose_pair_coordinates import build, candidates, decode, mapped_table, prepare


class PairCoordinateTests(unittest.TestCase):
    def setUp(self):
        self.code = PolarCode(4, 16, 4)
        self.keys = [integer(row) for row in self.code.encode(np.eye(4, dtype=np.uint8)).T]
        self.channels = np.random.default_rng(55121).normal(size=(16, 4))
        self.constraints = (((9, 1),), ((9, 0), (6, 1)))
        self.prepared = prepare(self.keys, 4, self.channels, self.constraints)

    def reference(self, indices):
        probability, values = np.zeros((16, 16)), []
        for pair in itertools.product(range(16), repeat=2):
            if not all(all((w & k).bit_count() % 2 == rhs for k, rhs in path) for w, path in zip(pair, self.constraints)):
                continue
            coded = self.code.encode(np.array([bits(w, 4) for w in pair]))
            score = self.channels[indices, (2 * coded[0] + coded[1])[indices]].sum()
            values.append((pair, float(score)))
        normalizer = logsumexp([score for _, score in values])
        for pair, score in values:
            probability[pair] = math.exp(score - normalizer)
        return probability, float(normalizer - math.log(len(values)))

    def test_variable_change_preserves_every_legal_word_and_code_symbol(self):
        p = self.prepared
        for role in (0, 1):
            words = []
            for coordinate in range(1 << p['sizes'][role]):
                value = coordinate << (p['dimension'] - p['sizes'][role])
                word = decode(p, role, value)
                words.append(word)
                coded = np.array([(key & value).bit_count() % 2 for key in p['keys'][role]]) ^ p['offsets'][role]
                np.testing.assert_array_equal(coded, self.code.encode(bits(word, 4)))
            expected = [w for w in range(16) if all((w & k).bit_count() % 2 == rhs for k, rhs in self.constraints[role])]
            self.assertEqual(sorted(words), expected)
        for j, output in enumerate(p['selected']):
            self.assertEqual(p['keys'][0][output], 1 << (p['dimension'] - j - 1))
            self.assertEqual(p['keys'][1][output], 1 << (p['dimension'] - j - 1))

    def test_absorbed_local_factors_have_exact_rank_one_law_and_evidence(self):
        engine, _ = build(self.prepared, self.channels, 1, local_only=True)
        expected, log_evidence = self.reference(self.prepared['local'])
        np.testing.assert_allclose(mapped_table(engine, self.prepared, 16), expected, atol=2e-14)
        self.assertAlmostEqual(2 * engine.log_scale, log_evidence, places=12)
        self.assertTrue(all(core.shape == (1, 4, 1) for core in engine.cores))

    def test_full_exact_train_matches_original_likelihood_after_inverse_mapping(self):
        engine, _ = build(self.prepared, self.channels, 64)
        expected, log_evidence = self.reference(list(range(16)))
        np.testing.assert_allclose(mapped_table(engine, self.prepared, 16), expected, atol=2e-14)
        self.assertAlmostEqual(2 * engine.log_scale, log_evidence, places=12)

    def test_fixed_roles_and_constant_factors_preserve_source_normalization(self):
        fixed = tuple((1 << j, (11 >> j) & 1) for j in range(4))
        p = prepare(self.keys, 4, self.channels, (fixed, fixed))
        engine, meta = build(p, self.channels, 1)
        self.assertEqual(meta['remaining_factor_count'], 0)
        code = self.code.encode(bits(11, 4))
        self.assertAlmostEqual(2 * engine.log_scale, self.channels[np.arange(16), 3 * code].sum(), places=12)
        self.assertEqual(decode(p, 0, 0), 11)
        self.assertAlmostEqual(engine.mass(), 1., places=13)

    def test_coordinate_change_removes_the_selected_cross_parity_rank_obstruction(self):
        code = PolarCode(6, 32, 8)
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        channels = np.zeros((32, 4)); channels[[1, 2, 3]] = np.array([1.4, 1.4, -1.4, -1.4])
        p = prepare(keys, 6, channels, ((), ()))
        changed, _ = build(p, channels, 1)
        original, _, _, _ = build_train(keys, 6, channels, ((), ()), 1, range(32))
        coded = code.encode(np.array([bits(w, 6) for w in range(64)]))
        logs = np.sum(channels[np.arange(32)[None, None], 2 * coded[:, None] + coded[None, :]], axis=2)
        exact = np.exp(logs - logsumexp(logs))
        np.testing.assert_allclose(mapped_table(changed, p, 64), exact, atol=2e-14)
        self.assertGreater(np.abs(original.table() ** 2 - exact).sum() / 2, .1)

    def test_bounded_candidates_stay_in_the_source_cells_and_selection_is_deterministic(self):
        p = prepare(self.keys, 4, self.channels, self.constraints)
        self.assertEqual(p['selected'], self.prepared['selected'])
        self.assertEqual(p['keys'], self.prepared['keys'])
        pairs, _ = candidates(p, self.channels, 2, width=8)
        self.assertLessEqual(len(pairs), 8)
        for pair in pairs:
            self.assertTrue(all(all((w & k).bit_count() % 2 == rhs for k, rhs in path) for w, path in zip(pair, self.constraints)))

    def test_fractional_passes_preserve_full_likelihood_and_source_evidence_without_truncation(self):
        expected, log_evidence = self.reference(list(range(16)))
        engine, meta = build(self.prepared, self.channels, 64, passes=4)
        np.testing.assert_allclose(mapped_table(engine, self.prepared, 16), expected, atol=3e-14)
        self.assertAlmostEqual(2 * engine.log_scale, log_evidence, places=11)
        self.assertEqual(meta['work']['updates'], 4 * len(self.prepared['remaining']))

    def test_fractional_local_passes_include_likelihood_once_and_source_prior_once(self):
        engine, _ = build(self.prepared, self.channels, 1, local_only=True, passes=4)
        expected, log_evidence = self.reference(self.prepared['local'])
        np.testing.assert_allclose(mapped_table(engine, self.prepared, 16), expected, atol=2e-14)
        self.assertAlmostEqual(2 * engine.log_scale, log_evidence, places=12)
        self.assertTrue(all(core.shape == (1, 4, 1) for core in engine.cores))
        fixed = tuple((1 << j, (11 >> j) & 1) for j in range(4))
        p = prepare(self.keys, 4, self.channels, (fixed, fixed))
        engine, _ = build(p, self.channels, 1, passes=4)
        coded = self.code.encode(bits(11, 4))
        self.assertAlmostEqual(2 * engine.log_scale, self.channels[np.arange(16), 3 * coded].sum(), places=12)

    def test_fractional_local_updates_transport_the_amplitude_error_bound(self):
        engine, _ = build(self.prepared, self.channels, 1, passes=4)
        expected, log_evidence = self.reference(list(range(16)))
        amplitude = engine.table()
        target = np.zeros_like(amplitude)
        for a, b in np.ndindex(amplitude.shape):
            if any(value & ((1 << (self.prepared['dimension'] - size)) - 1)
                   for value, size in zip((a, b), self.prepared['sizes'])):
                continue
            target[a, b] = math.sqrt(expected[decode(self.prepared, 0, a), decode(self.prepared, 1, b)])
        target *= math.exp(log_evidence / 2 - engine.log_scale)
        self.assertLessEqual(np.linalg.norm(amplitude - target), math.exp(engine.log_error) + 1e-12)

    def test_invalid_fractional_schedule_is_rejected(self):
        for passes in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                build(self.prepared, self.channels, 2, passes=passes)


if __name__ == '__main__':
    unittest.main()
