"""Finite checks for the exact root CRC/payload readout and unchanged native list recursion."""

import unittest

import numpy as np

from baselines.polar import append_crc, polar_transform
from framework.polar_deferred_readout import DeferredReadoutPolarCode
from framework.polar_repetition_scl import RepetitionPolarCode


class DeferredReadoutTest(unittest.TestCase):
    def compare(self, reference, candidate, llr):
        inputs = llr.copy()
        old_words, old_metrics = reference.decode_list(llr)
        new_words, new_metrics = candidate.decode_list(llr)
        np.testing.assert_array_equal(llr, inputs)
        self.assertEqual(old_words.shape, new_words.shape)
        self.assertEqual(old_words.dtype, new_words.dtype)
        self.assertEqual(old_words.tobytes(), new_words.tobytes())
        self.assertEqual(old_metrics.dtype, new_metrics.dtype)
        self.assertEqual(old_metrics.tobytes(), new_metrics.tobytes())
        if len(new_words):
            signs = 1. - 2.*candidate.encode(new_words)
            np.testing.assert_allclose(new_metrics, np.logaddexp(0., -llr * signs).sum(axis=1), rtol=5e-12, atol=5e-12)
        return len(new_words)

    def test_queries_ties_and_numerical_order(self):
        rng = np.random.default_rng(441028)
        for n, b, c, width in ((2, 1, 0, 2), (8, 4, 0, 3), (8, 2, 4, 5), (16, 2, 8, 9),
                               (32, 4, 12, 3), (32, 4, 16, 8), (512, 87, 16, 128)):
            with self.subTest(n=n, crc=c):
                old, new = RepetitionPolarCode(b, n, c, width), DeferredReadoutPolarCode(b, n, c, width)
                for llr in (np.zeros(n), np.full(n, -0.), np.arange(n, dtype=float)%3 - 1.,
                            rng.normal(size=2*n)[1::2], np.full(n, 1e-14), rng.choice([-45., 45.], size=n)):
                    self.compare(old, new, llr)

    def test_zero_and_multiple_candidates(self):
        old, new = RepetitionPolarCode(2, 8, 4, 1), DeferredReadoutPolarCode(2, 8, 4, 1)
        # A deliberately CRC-invalid inner word gives a unique wrong path at list width one.
        data = np.zeros(8, dtype=np.uint8)
        data[new.information[-1]] = 1
        self.assertEqual(self.compare(old, new, 40.*(1. - 2.*polar_transform(data))), 0)
        old, new = RepetitionPolarCode(2, 8, 4, 64), DeferredReadoutPolarCode(2, 8, 4, 64)
        self.assertEqual(self.compare(old, new, np.zeros(8)), 4)
        old, new = RepetitionPolarCode(3, 8, 0, 8), DeferredReadoutPolarCode(3, 8, 0, 8)
        self.assertEqual(self.compare(old, new, np.zeros(8)), 8)

    def test_root_all_inner_words_and_stable_metric_ties(self):
        code = DeferredReadoutPolarCode(4, 8, 4, 13)
        data = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
        order = np.random.default_rng(919).permutation(len(data))
        data = data[order]
        u = np.zeros((len(data), code.n), dtype=np.uint8)
        u[:, code.information] = data
        metrics = np.arange(len(data), dtype=float)%3
        valid = np.flatnonzero(np.all(append_crc(data[:, :4], 4) == data, axis=1))
        expected = valid[np.argsort(metrics[valid], kind="stable")]
        words, scores = code._readout(polar_transform(u), metrics)
        np.testing.assert_array_equal(words, data[expected, :4])
        np.testing.assert_array_equal(scores, metrics[expected])
        self.assertTrue(words.flags.c_contiguous)

    def test_independent_word_remainder_actual_basis(self):
        code = DeferredReadoutPolarCode(87, 512, 16, 128)
        self.assertEqual(code._syndromes.nbytes, 6656)
        data = np.vstack((np.eye(code.k, dtype=np.uint8), append_crc(np.eye(87, dtype=np.uint8), 16)))
        u = np.zeros((len(data), code.n), dtype=np.uint8)
        u[:, code.information] = data
        expected = []
        for row in data:
            value = int("".join(map(str, row)), 2)
            while value.bit_length() > 16:
                value ^= 0x11021 << (value.bit_length()-17)
            expected.append(value)
        beta = polar_transform(u)
        packed = np.packbits(beta[:, code.information], axis=1)
        seen = np.bitwise_xor.reduce(code._syndromes[np.arange(packed.shape[1]), packed], axis=1)
        np.testing.assert_array_equal(seen, expected)

    def test_invalid_inputs(self):
        code = DeferredReadoutPolarCode(2, 8, 4, 5)
        for llr in (np.zeros(4), np.zeros((1, 8)), np.full(8, np.inf), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                code.decode_list(llr)
        for args in ((9, 8, 0), (1, 3, 0), (1, 8, 1), (2, 8, 4, 0)):
            with self.assertRaises(ValueError):
                DeferredReadoutPolarCode(*args)


if __name__ == "__main__":
    unittest.main()
