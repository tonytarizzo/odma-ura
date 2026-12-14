"""Exhaustive independent checks of procedural two-user amplitude updates and selected queries."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from diagnose_pair_amplitude import PairAmplitude, compare, count_tails
from framework.polar_tractable import integer


class PairAmplitudeTests(unittest.TestCase):
    def test_general_characters_and_zero_keys_match_exact_amplitudes(self):
        rng = np.random.default_rng(410)
        for b in (1, 2, 3, 6):
            engine = PairAmplitude(b, 64)
            exact = np.full((1 << b, 1 << b), 2. ** -b)
            for j in range(7):
                g, h = (0, 0) if j == 0 else (int(rng.integers(1 << b)), int(rng.integers(1 << b)))
                logs = rng.normal(size=4)
                engine.update(g, h, logs)
                for a, c in itertools.product(range(1 << b), repeat=2):
                    index = 2 * ((a & g).bit_count() % 2) + ((c & h).bit_count() % 2)
                    exact[a, c] *= math.exp(logs[index])
                np.testing.assert_allclose(engine.table() * math.exp(engine.log_scale), exact, rtol=2e-12, atol=1e-12)
                self.assertAlmostEqual(engine.mass(), 1., places=12)

    def test_actual_crc_code_matches_full_two_user_likelihood(self):
        code = PolarCode(6, 32, 8)
        payloads = np.array(list(itertools.product((0, 1), repeat=6)), dtype=np.uint8)
        signs = 1 - 2 * code.encode(payloads).astype(int)
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        rng = np.random.default_rng(411)
        y, amplitude, variance = rng.normal(size=32), np.full(32, 1 / math.sqrt(32)), .7
        engine = PairAmplitude(6, 64)
        for j, key in enumerate(keys):
            engine.update(key, key, -.25 * (np.log(2 * np.pi * variance) +
                (y[j] - amplitude[j] * np.array([2, 0, 0, -2])) ** 2 / variance))
        logs = -.5 * np.sum(np.log(2 * np.pi * variance) +
            (y - amplitude * (signs[:, None] + signs[None, :])) ** 2 / variance, axis=2)
        exact = np.exp(logs - logsumexp(logs))
        self.assertAlmostEqual(2 * engine.log_scale, float(logsumexp(logs) - math.log(4096)), places=10)
        np.testing.assert_allclose(engine.table() ** 2, exact, atol=1e-13, rtol=1e-10)
        for word in (0, 13, 63):
            np.testing.assert_allclose(engine.tails(word), count_tails(exact)[word], atol=1e-13)

    def test_rounding_bound_and_normalized_tv_survive_continuation(self):
        rng = np.random.default_rng(412)
        for rank in (1, 2, 4):
            engine = PairAmplitude(4, rank)
            exact = np.full((16, 16), 1 / 16)
            for _ in range(10):
                g, h = map(int, rng.integers(16, size=2))
                logs = rng.normal(size=4) * .2
                engine.update(g, h, logs)
                for a, b in itertools.product(range(16), repeat=2):
                    exact[a, b] *= math.exp(logs[2 * ((a & g).bit_count() % 2) + ((b & h).bit_count() % 2)])
                scaled = exact * math.exp(-engine.log_scale)
                error = np.linalg.norm(scaled - engine.table())
                bound = math.exp(engine.log_error)
                self.assertLessEqual(error, bound + 1e-12)
                probability = exact ** 2 / np.sum(exact ** 2)
                tv = np.sum(abs(probability - engine.table() ** 2)) / 2
                self.assertLessEqual(tv, min(1., bound) + 1e-12)
                self.assertTrue(all(c.shape[2] <= rank for c in engine.cores))

    def test_prefix_beam_matches_exhaustive_prefix_masses(self):
        engine = PairAmplitude(4, 3)
        engine.update(11, 13, np.array([.1, -.7, .3, -.2]))
        engine.update(7, 3, np.array([-.5, .1, -.2, .4]))
        probability = engine.table() ** 2
        for width in (5, 256):
            prefixes = [(0, 0)]
            for depth in range(1, 5):
                candidates = []
                for a, b in prefixes:
                    for x, y in itertools.product((0, 1), repeat=2):
                        c, d = 2 * a + x, 2 * b + y
                        block = 1 << (4 - depth)
                        mass = probability[c * block:(c + 1) * block, d * block:(d + 1) * block].sum()
                        candidates.append((float(mass), c, d))
                prefixes = [(a, b) for _, a, b in sorted(candidates, key=lambda row: (-row[0], row[1], row[2]))[:width]]
            beam, work = engine.beam(width)
            # Exact ties can reorder after QR; the retained probability threshold must agree.
            np.testing.assert_allclose(sorted([p for _, _, p in beam]), sorted([probability[a, b] for a, b in prefixes]), atol=1e-13)
            self.assertLessEqual(work['expansions'], 4 * 4 * width)
            for a, b, p in beam:
                self.assertAlmostEqual(p, probability[a, b], places=13)

    def test_selected_count_queries_and_source_partition_consistency(self):
        engine = PairAmplitude(5, 2)
        engine.update(21, 7, np.array([-.2, .3, -.4, .2]))
        engine.update(14, 25, np.array([.1, -.5, .2, -.1]))
        exact = engine.table() ** 2
        for word in range(32):
            np.testing.assert_allclose(engine.tails(word), count_tails(exact)[word], atol=2e-14)
        total = 0.
        for symbol in range(4):
            masks = np.ones((5, 4)); masks[0] = 0; masks[0, symbol] = 1
            total += engine.mass(masks)
        self.assertAlmostEqual(total, engine.mass(), places=13)

    def test_readout_regret_detects_lost_multiplicity(self):
        exact = np.array([[.7, .1], [.1, .1]])
        approximate = np.array([[.1, .1], [.1, .7]])
        result = compare(exact, approximate, (0, 0))
        self.assertAlmostEqual(result['count_action_regret'], .6)
        self.assertAlmostEqual(result['tv'], .6)

    def test_large_payload_queries_do_not_enumerate(self):
        engine = PairAmplitude(87, 2)
        engine.update((1 << 86) | 17, (1 << 83) | 25, np.array([.1, -.1, -.2, .2]))
        self.assertAlmostEqual(engine.mass(), 1., places=12)
        tails = engine.tails(19)
        self.assertTrue(np.all(np.isfinite(tails)))
        beam, _ = engine.beam(2)
        self.assertEqual(len(beam), 2)
        with self.assertRaises(ValueError):
            engine.table()

    def test_independent_cross_parities_have_product_singular_spectrum(self):
        code = PolarCode(6, 32, 8)
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        selected, fields = [keys[j] for j in (1, 2, 3)], np.array([.2, .4, .9])
        amplitude = np.array([[math.exp(sum(t * (-1) ** ((g & ((a << 3) | b)).bit_count() % 2)
                                               for t, g in zip(fields, selected))) for b in range(8)] for a in range(8)])
        amplitude /= np.linalg.norm(amplitude)
        spectrum = np.linalg.svd(amplitude, compute_uv=False) ** 2
        probabilities = np.tanh(fields) ** 2 / (1 + np.tanh(fields) ** 2)
        expected = [np.prod([p if bit else 1 - p for p, bit in zip(probabilities, pattern)])
                    for pattern in itertools.product((0, 1), repeat=3)]
        np.testing.assert_allclose(spectrum, sorted(expected, reverse=True), atol=3e-15, rtol=2e-13)

    def test_sharp_parity_probability_obstruction_allows_signed_amplitudes(self):
        rng, q = np.random.default_rng(413), 8
        target = np.eye(q) / q
        for rank in (1, 2, 4, 7):
            for _ in range(10):
                amplitude = rng.normal(size=(q, rank)) @ rng.normal(size=(rank, q))
                amplitude /= np.linalg.norm(amplitude)
                affinity = np.sum(abs(amplitude.diagonal())) / math.sqrt(q)
                tv = np.abs(amplitude ** 2 - target).sum() / 2
                self.assertLessEqual(affinity, math.sqrt(rank / q) + 1e-13)
                self.assertGreaterEqual(tv, 1 - math.sqrt(rank / q) - 1e-13)


if __name__ == '__main__':
    unittest.main()
