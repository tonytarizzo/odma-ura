"""Repetition metrics, complete reconstruction and stable parent/bit branch order."""

from itertools import product
import unittest

import numpy as np

from baselines.polar import PolarCode, polar_transform
from framework.polar_fast_scl import RateZeroPolarCode
from framework.polar_repetition_scl import RepetitionPolarCode, _repetition_update


def recursive_repetition(alpha, metrics, list_size):
    width = alpha.shape[1]
    if width == 1:
        both = metrics[:, None] + np.logaddexp(0., -alpha * np.array([1., -1.]))
        chosen = np.argsort(both.ravel(), kind="stable")[:list_size]
        bits = (chosen % 2).astype(np.uint8)[:, None]
        return bits, bits, both.ravel()[chosen], chosen // 2
    half = width // 2
    a, b = alpha[:, :half], alpha[:, half:]
    left_alpha = np.logaddexp(0., a + b) - np.logaddexp(a, b)
    after_frozen = metrics + np.logaddexp(0., -left_alpha).sum(axis=1)
    right, right_u, final, origins = recursive_repetition(a + b, after_frozen, list_size)
    return np.concatenate((right, right), axis=1), np.concatenate((np.zeros_like(right_u), right_u), axis=1), final, origins


class RepetitionPolarCodeTest(unittest.TestCase):
    def test_original_encoder_and_exact_constituent_classification(self):
        for bits, length, crc in ((1, 2, 0), (2, 4, 0), (3, 16, 4), (6, 32, 8), (87, 512, 16)):
            original, fast = PolarCode(bits, length, crc, 128), RepetitionPolarCode(bits, length, crc, 128)
            np.testing.assert_array_equal(fast.information, original.information)
            np.testing.assert_array_equal(fast.frozen, original.frozen)
            payloads = np.array([np.zeros(bits), np.ones(bits), np.arange(bits) % 2], dtype=np.uint8)
            np.testing.assert_array_equal(fast.encode(payloads), original.encode(payloads))
            width = 2
            while width <= length:
                for start in range(0, length, width):
                    expected = original.frozen[start:start + width - 1].all() and not original.frozen[start + width - 1]
                    self.assertEqual(bool(fast._repetition[(length + start) // width]), bool(expected))
                width *= 2

    def test_direct_metric_parent_ancestry_and_u_beta_reconstruction(self):
        for width in (2, 4, 8, 16):
            alpha = np.sin(np.arange(3 * width).reshape(3, width) * .63 + .17)
            incoming = np.array([.13, .71, .29])
            for size in (1, 2, 3, 6):
                beta, u, metrics, origins = _repetition_update(alpha, incoming, size)
                old_beta, old_u, old_metrics, old_origins = recursive_repetition(alpha, incoming, size)
                np.testing.assert_array_equal(beta, old_beta)
                np.testing.assert_array_equal(u, old_u)
                np.testing.assert_array_equal(origins, old_origins)
                np.testing.assert_allclose(metrics, old_metrics, rtol=5e-12, atol=5e-12)
                np.testing.assert_array_equal(polar_transform(u), beta)
                direct = incoming[origins] + np.logaddexp(0., -(1. - 2. * beta) * alpha[origins]).sum(axis=1)
                np.testing.assert_array_equal(metrics, direct)
                self.assertFalse(u[:, :-1].any())

    def test_exact_ties_keep_incoming_parent_then_bit_order_without_presorting(self):
        for width in (2, 4, 8):
            alpha, incoming = np.zeros((3, width)), np.array([1., 0., 0.])
            for size in (1, 2, 3, 4, 6):
                beta, u, metrics, origins = _repetition_update(alpha, incoming, size)
                order = [(1, 0), (1, 1), (2, 0), (2, 1), (0, 0), (0, 1)][:size]
                self.assertEqual(list(zip(origins.tolist(), u[:, -1].tolist(), strict=True)), order)
                old = recursive_repetition(alpha, incoming, size)
                np.testing.assert_array_equal(beta, old[0])
                np.testing.assert_array_equal(u, old[1])
                np.testing.assert_array_equal(origins, old[3])
                np.testing.assert_allclose(metrics, old[2], rtol=5e-12, atol=5e-12)

    def test_complete_tiny_lists_match_legal_codewords_and_original_channel_metrics(self):
        for bits, length, crc, coordinates in ((2, 4, 0, (0, 1, 2, 3)), (3, 8, 0, (0, 1, 4, 7)),
                                               (3, 16, 4, (0, 3, 8, 15))):
            code = RepetitionPolarCode(bits, length, crc, 1 << (bits + crc))
            payloads = np.array(list(product((0, 1), repeat=bits)), dtype=np.uint8)
            signs = 1. - 2. * code.encode(payloads)
            for values in product((-2., 0., 2.), repeat=4):
                llr = np.zeros(length); llr[list(coordinates)] = values
                decoded, metrics = code.decode_list(llr)
                expected = dict(zip(map(tuple, payloads), np.logaddexp(0., -signs * llr).sum(axis=1), strict=True))
                self.assertEqual(set(map(tuple, decoded)), set(expected))
                for payload, metric in zip(decoded, metrics, strict=True):
                    self.assertAlmostEqual(metric, expected[tuple(payload)], places=12)

    def test_bounded_crc_lists_and_zero_input_remain_valid(self):
        for size in (1, 2, 4, 8, 128):
            code, old = RepetitionPolarCode(3, 16, 4, size), RateZeroPolarCode(3, 16, 4, size)
            zero, _ = code.decode_list(np.zeros(16))
            np.testing.assert_array_equal(zero, old.decode_list(np.zeros(16))[0])
            for llr in (np.linspace(-2., 3., 16), np.array([0., 2., -2., 0.] * 4)):
                payloads, metrics = code.decode_list(llr)
                self.assertLessEqual(len(payloads), size)
                self.assertEqual(payloads.shape, (len(metrics), 3))
                self.assertTrue(np.all(np.diff(metrics) >= 0))
                direct = (np.logaddexp(0., -(1. - 2. * code.encode(payloads)) * llr).sum(axis=1)
                          if len(payloads) else np.empty(0))
                np.testing.assert_allclose(metrics, direct, rtol=5e-12, atol=5e-12)

    def test_invalid_llr_contract_and_no_input_or_old_code_mutation(self):
        old, code = RateZeroPolarCode(3, 16, 4, 128), RepetitionPolarCode(3, 16, 4, 128)
        llr, frozen, information = np.linspace(-1., 2., 16), old.frozen.copy(), old.information.copy()
        before = llr.copy()
        code.decode_list(llr)
        np.testing.assert_array_equal(llr, before)
        np.testing.assert_array_equal(old.frozen, frozen)
        np.testing.assert_array_equal(old.information, information)
        for invalid in (np.zeros(15), np.zeros((1, 16)), np.full(16, np.inf), np.full(16, np.nan)):
            with self.assertRaisesRegex(ValueError, "finite LLR"):
                code.decode_list(invalid)


if __name__ == "__main__":
    unittest.main()
