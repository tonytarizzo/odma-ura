"""Exact marginal and cavity controls for projected-code extrinsic guidance."""

from itertools import product
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_projection_extrinsic import DerivativeFactor, ProjectionExtrinsicCode


def words(dimension):
    return np.array(list(product((0, 1), repeat=dimension)), np.uint8)


def supercode_words(code, pairs):
    original = code.encode(words(code.payload_bits))
    image = np.unique(original[:, pairs[:, 0]] ^ original[:, pairs[:, 1]], axis=0)
    kernel = words(len(pairs))
    result = []
    for projected in image:
        full = np.zeros((len(kernel), code.n), np.uint8)
        full[:, pairs[:, 0]] = kernel
        full[:, pairs[:, 1]] = kernel ^ projected
        result.append(full)
    return np.concatenate(result), len(image)


class ProjectionExtrinsicTest(unittest.TestCase):
    def test_exact_full_supercode_scalar_marginals(self):
        rng = np.random.default_rng(962701)
        for b, n, crc in ((3, 8, 4), (3, 16, 4)):
            code = PolarCode(b, n, crc)
            decoder = ProjectionExtrinsicCode(code)
            llr = rng.normal(size=n) * 2
            messages, _ = decoder.messages(llr)
            for factor, message in zip(decoder.factors, messages):
                full, image_size = supercode_words(code, factor.pairs)
                self.assertEqual(image_size, 1 << factor.rank)
                self.assertEqual(len(full), 1 << (n // 2 + factor.rank))
                score = (1 - 2.0 * full) @ llr / 2
                for coordinate in range(n):
                    exact = logsumexp(score[full[:, coordinate] == 0]) - logsumexp(score[full[:, coordinate] == 1])
                    self.assertAlmostEqual(llr[coordinate] + message[coordinate], exact, places=12)

    def test_message_excludes_own_original_observation(self):
        decoder = ProjectionExtrinsicCode(PolarCode(6, 32, 8))
        llr = np.random.default_rng(962702).normal(size=32) * 3
        reference, _ = decoder.messages(llr)
        for coordinate in (0, 1, 9, 20, 31):
            for change in (-1000., -7., 12., 1000.):
                modified = llr.copy()
                modified[coordinate] += change
                messages, _ = decoder.messages(modified)
                np.testing.assert_allclose(messages[:, coordinate], reference[:, coordinate], atol=3e-12, rtol=1e-11)

    def test_fixed_projected_parity_is_exact(self):
        generator = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], np.uint8)
        factor = DerivativeFactor(generator, 1)
        self.assertEqual(factor.rank, 0)
        llr = np.array([-3., 2., 4., -.1])
        message, _ = factor.message(llr)
        np.testing.assert_array_equal(message, llr[[1, 0, 3, 2]])

    def test_unconstrained_projected_image_has_zero_extrinsic(self):
        generator = np.array([[1, 0], [0, 0], [0, 1], [0, 0]], np.uint8)
        factor = DerivativeFactor(generator, 1)
        self.assertEqual(factor.rank, 2)
        message, _ = factor.message(np.array([7., -4., .3, 5.]))
        np.testing.assert_allclose(message, 0, atol=2e-15)

    def test_aggregation_and_original_channel_reranking(self):
        code = PolarCode(6, 32, 8)
        decoder = ProjectionExtrinsicCode(code, list_size=1 << code.k)
        llr = np.random.default_rng(962703).normal(size=32)
        messages, _ = decoder.messages(llr)
        expected, _ = decoder.decoder.decode_list(llr + messages.mean(axis=0))
        expected_scores = (1 - 2.0 * code.encode(expected)) @ llr / 2
        order = np.argsort(-expected_scores, kind="stable")
        found, meta = decoder.query(llr)
        np.testing.assert_array_equal(found, expected[order])
        np.testing.assert_allclose(meta["physical_scores"], expected_scores[order], atol=2e-14)
        self.assertEqual(len(found), 1 << code.payload_bits)
        self.assertEqual(len({tuple(p) for p in found}), len(found))

    def test_truth_observer_invariance(self):
        code = PolarCode(6, 32, 8)
        decoder = ProjectionExtrinsicCode(code)
        llr = np.random.default_rng(962704).normal(size=32)
        baseline, baseline_meta = decoder.query(llr)
        for truth in words(6)[::9]:
            found, meta = decoder.query(llr, truth=truth)
            np.testing.assert_array_equal(found, baseline)
            self.assertEqual(meta["physical_scores"], baseline_meta["physical_scores"])
            self.assertEqual(meta["truth_in_candidates"], any(np.array_equal(p, truth) for p in found))

    def test_large_fixed_structure_without_channel_outcomes(self):
        decoder = ProjectionExtrinsicCode(PolarCode(87, 512, 16))
        self.assertEqual(decoder.metadata["directions"], [128, 256, 384])
        self.assertEqual([f.rank for f in decoder.factors], [17, 11, 17])
        self.assertEqual(decoder.metadata["table_entries"], 2 * (1 << 17) + (1 << 11))
        self.assertEqual(decoder.metadata["fwht_additions"], 2 * 17 * (1 << 17) + 11 * (1 << 11))
        messages, _ = decoder.messages(np.zeros(512))
        np.testing.assert_array_equal(messages, 0)

    def test_validation(self):
        decoder = ProjectionExtrinsicCode(PolarCode(6, 32, 8))
        with self.assertRaises(ValueError):
            decoder.query(np.zeros(31))
        with self.assertRaises(ValueError):
            decoder.query(np.full(32, np.nan))
        with self.assertRaises(ValueError):
            decoder.query(np.zeros(32), truth=np.zeros(5))


if __name__ == "__main__":
    unittest.main()
