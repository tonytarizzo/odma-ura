"""Min-plus prefix pruning checked by exhaustive future minimization, independently of tree recursion."""

from itertools import product
import unittest

import numpy as np

from baselines.polar import PolarCode, append_crc
from framework.polar_maxlog import MaxLogPolarCode


def exhaustive_prefix_list(code, llr):
    inputs = np.array(list(product((0, 1), repeat=code.n)), dtype=np.uint8)
    output = np.stack([np.bitwise_xor.reduce(inputs[:, [i for i in range(code.n) if i & j == j]], axis=1)
                       for j in range(code.n)], axis=1)
    energy = ((output != (llr < 0)) * np.abs(llr)).sum(1)
    prefixes = [()]
    for depth in range(code.n):
        expanded = [prefix + (bit,) for prefix in prefixes for bit in ((0,) if code.frozen[depth] else (0, 1))]
        costs = [float(energy[np.all(inputs[:, :depth + 1] == prefix, axis=1)].min()) for prefix in expanded]
        order = np.arange(len(expanded)) if code.frozen[depth] else np.argsort(costs, kind="stable")[:code.list_size]
        prefixes = [expanded[index] for index in order]
    data = np.array(prefixes, dtype=np.uint8)[:, code.information]
    payloads = data[:, :code.payload_bits]
    valid = np.all(append_crc(payloads, code.crc_bits) == data, axis=1)
    selected = np.flatnonzero(valid)
    metrics = (np.logaddexp(0., -(1. - 2. * code.encode(payloads[selected])) * llr).sum(1)
               if len(selected) else np.empty(0))
    order = np.argsort(metrics, kind="stable")
    return payloads[selected][order], metrics[order]


class MaxLogPolarCodeTest(unittest.TestCase):
    def test_bounded_prefix_pruning_matches_exhaustive_minimum(self):
        for bits, length, crc in ((1, 2, 0), (2, 4, 0), (3, 8, 4)):
            vectors = [np.zeros(length), np.resize([.5, -1., 2., -.25], length), np.resize([8., -8., 0., 1.], length)]
            for size in (1, 2, 3, 8, 128):
                code = MaxLogPolarCode(bits, length, crc, size)
                for llr in vectors:
                    actual, metric = code.decode_list(llr)
                    expected, cost = exhaustive_prefix_list(code, llr)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_allclose(metric, cost, atol=1e-12, rtol=0.)

    def test_wide_small_lists_cover_exact_legal_support_and_channel_metrics(self):
        for bits, length, crc in ((3, 8, 4), (3, 16, 4)):
            code = MaxLogPolarCode(bits, length, crc, 1 << (bits + crc))
            for llr in (np.zeros(length), np.sin(np.arange(length) * .37), np.resize([1000., -1000.], length)):
                actual, metrics = code.decode_list(llr)
                self.assertEqual(set(map(tuple, actual)), set(product((0, 1), repeat=bits)))
                direct = np.logaddexp(0., -(1. - 2. * code.encode(actual)) * llr).sum(1)
                np.testing.assert_allclose(metrics, direct, atol=5e-12, rtol=5e-12)

    def test_original_large_encoder_and_noiseless_complete_messages(self):
        old, code = PolarCode(87, 512, 16, 128), MaxLogPolarCode(87, 512, 16, 128)
        np.testing.assert_array_equal(old.information, code.information)
        for payload in (np.zeros(87, dtype=np.uint8), np.ones(87, dtype=np.uint8), (np.arange(87) % 2).astype(np.uint8)):
            np.testing.assert_array_equal(old.encode(payload), code.encode(payload))
            llr = 12 * (1. - 2. * old.encode(payload))
            before = llr.copy()
            found, metrics = code.decode_list(llr)
            self.assertTrue(any(np.array_equal(row, payload) for row in found))
            direct = np.logaddexp(0., -(1. - 2. * old.encode(found)) * llr).sum(1)
            np.testing.assert_allclose(metrics, direct, atol=5e-12, rtol=5e-12)
            np.testing.assert_array_equal(llr, before)

    def test_invalid_llrs_are_explicit(self):
        code = MaxLogPolarCode(3, 8, 4, 128)
        for llr in (np.zeros(7), np.zeros((1, 8)), np.full(8, np.nan), np.full(8, np.inf)):
            with self.assertRaisesRegex(ValueError, "finite LLR"):
                code.decode_list(llr)


if __name__ == "__main__":
    unittest.main()
