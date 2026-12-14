"""Exact finite controls for root conditioning and CRC-coset reconstruction."""

from itertools import product
import unittest

import numpy as np

from baselines.polar import PolarCode, append_crc
from framework.polar_conditional_projection import ConditionalProjectionCode


class ConditionalProjectionTest(unittest.TestCase):
    def test_exhaustive_coset_and_original_likelihood(self):
        rng = np.random.default_rng(925017)
        for b, n, crc in ((3, 16, 4), (6, 32, 8), (8, 32, 8)):
            code = PolarCode(b, n, crc)
            decoder = ConditionalProjectionCode(code, prefix_list_size=2048, right_list_size=1 << code.k)
            suffixes = np.array(list(product((0, 1), repeat=decoder.right.payload_bits)), np.uint8)
            for j, prefix in enumerate(decoder.prefixes):
                payloads = np.concatenate((np.broadcast_to(prefix, (len(suffixes), len(prefix))), suffixes), axis=1)
                right = decoder.right.encode(suffixes) ^ decoder.crc_cosets[j]
                words = np.concatenate((decoder.left_words[j] ^ right, right), axis=1)
                np.testing.assert_array_equal(code.encode(payloads), words)
                llr = rng.normal(size=n)
                conditional = (llr[n // 2:] + (1 - 2.0 * decoder.left_words[j]) * llr[:n // 2])
                conditional *= 1 - 2.0 * decoder.crc_cosets[j]
                original = (1 - 2.0 * words) @ llr / 2
                right_scores = (1 - 2.0 * decoder.right.encode(suffixes)) @ conditional / 2
                np.testing.assert_allclose(original, right_scores, atol=2e-14)

    def test_full_finite_query_equals_exact_ml_and_support(self):
        rng = np.random.default_rng(925018)
        for b, n, crc in ((3, 16, 4), (6, 32, 8)):
            code = PolarCode(b, n, crc)
            decoder = ConditionalProjectionCode(code, prefix_list_size=2048, right_list_size=1 << code.k)
            payloads = np.array(list(product((0, 1), repeat=b)), np.uint8)
            for _ in range(4):
                llr = rng.normal(size=n) * 2
                found, meta = decoder.query(llr)
                exact = (1 - 2.0 * code.encode(payloads)) @ llr / 2
                np.testing.assert_array_equal(found, payloads[np.argsort(-exact, kind="stable")])
                np.testing.assert_allclose(meta["physical_scores"], np.sort(exact)[::-1], atol=2e-14)
                self.assertEqual(meta["work"]["right_decode_calls"], len(decoder.prefixes))

    def test_prefix_walsh_scores(self):
        rng = np.random.default_rng(925019)
        decoder = ConditionalProjectionCode(PolarCode(6, 32, 8))
        llr = rng.normal(size=32)
        pair = np.logaddexp(0, llr[:16] + llr[16:]) - np.logaddexp(llr[:16], llr[16:])
        expected = (1 - 2.0 * decoder.left_words) @ pair / 2
        np.testing.assert_allclose(decoder.prefix_scores(llr), expected, atol=2e-14)

    def test_restricted_parent_support_and_observer_invariance(self):
        code = PolarCode(6, 32, 8)
        decoder = ConditionalProjectionCode(code, prefix_list_size=2, right_list_size=1 << code.k)
        llr = np.random.default_rng(925020).normal(size=32)
        truth = np.array([1, 0, 1, 1, 0, 0], np.uint8)
        plain, _ = decoder.query(llr)
        observed, meta = decoder.query(llr, truth=truth)
        np.testing.assert_array_equal(plain, observed)
        selected = {b["prefix"] for b in meta["branches"]}
        for payload in plain:
            value = int(payload[:decoder.prefix_bits] @ (1 << np.arange(decoder.prefix_bits - 1, -1, -1)))
            self.assertIn(value, selected)
        self.assertEqual(len(plain), 2 * (1 << decoder.right.payload_bits))
        self.assertEqual(meta["work"]["right_decode_calls"], 2)

    def test_large_structure_and_cosets_without_channel_panel(self):
        code = PolarCode(87, 512, 16)
        decoder = ConditionalProjectionCode(code)
        self.assertEqual(decoder.prefix_bits, 11)
        self.assertEqual(decoder.right.payload_bits, 76)
        self.assertEqual(decoder.metadata["prefix_table_entries"], 2048)
        self.assertEqual(decoder.metadata["fwht_additions"], 22528)
        rng = np.random.default_rng(925021)
        for _ in range(8):
            j = int(rng.integers(2048))
            suffix = rng.integers(0, 2, 76, np.uint8)
            payload = np.concatenate((decoder.prefixes[j], suffix))
            right = decoder.right.encode(suffix) ^ decoder.crc_cosets[j]
            np.testing.assert_array_equal(code.encode(payload), np.concatenate((decoder.left_words[j] ^ right, right)))
            crc = append_crc(payload, 16)[-16:]
            np.testing.assert_array_equal(crc, append_crc(suffix, 16)[-16:] ^
                                          append_crc(np.concatenate((decoder.prefixes[j], np.zeros(76, np.uint8))), 16)[-16:])

    def test_rejects_information_set_substitution(self):
        with self.assertRaisesRegex(ValueError, "Actual right information set"):
            ConditionalProjectionCode(PolarCode(4, 32, 4))

    def test_invalid_inputs(self):
        decoder = ConditionalProjectionCode(PolarCode(6, 32, 8))
        with self.assertRaises(ValueError):
            decoder.query(np.zeros(31))
        with self.assertRaises(ValueError):
            decoder.query(np.full(32, np.nan))
        with self.assertRaises(ValueError):
            decoder.query(np.zeros(32), truth=np.zeros(5))


if __name__ == "__main__":
    unittest.main()
