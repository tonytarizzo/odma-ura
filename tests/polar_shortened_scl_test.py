"""Independent relaxed-prefix sums for the c[0]=0 binary specialization."""

import unittest

import numpy as np

from baselines.polar import PolarCode, append_crc, polar_transform
from framework.polar_shortened_scl import ShortenedPolarCode


def exhaustive_shortened_beam(code, llr):
    identifiers = np.arange(1 << code.n, dtype=np.uint64)
    u = ((identifiers[:, None] >> np.arange(code.n - 1, -1, -1, dtype=np.uint64)) & 1).astype(np.uint8)
    encoded = polar_transform(u)
    log_weights = -np.logaddexp(0., -(1. - 2. * encoded[:, 1:]) * llr[None, 1:]).sum(axis=1)
    weights = np.where(encoded[:, 0] == 0, np.exp(log_weights), 0.)
    prefixes = [0]
    for index in range(code.n):
        available = (0,) if code.frozen[index] else (0, 1)
        candidates = [2 * prefix + bit for prefix in prefixes for bit in available]
        groups = (identifiers >> np.uint64(code.n - index - 1)).astype(np.int64)
        masses = np.bincount(groups, weights=weights, minlength=1 << (index + 1))
        candidates = [prefix for prefix in candidates if masses[prefix] > 0.]
        if not code.frozen[index]:
            candidates.sort(key=lambda prefix: -masses[prefix])
            candidates = candidates[:code.list_size]
        prefixes = candidates
    data = u[prefixes][:, code.information]
    payloads = data[:, :code.payload_bits]
    valid = np.all(append_crc(payloads, code.crc_bits) == data, axis=1)
    selected = np.asarray(prefixes)[valid]
    order = np.argsort(-weights[selected], kind="stable")
    return payloads[valid][order], -np.log(weights[selected][order]) + np.logaddexp(0., -llr[0])


class ShortenedSCLTest(unittest.TestCase):
    def test_lists_match_exhaustive_future_sums_with_one_early_constraint(self):
        llrs = [np.array([(-1)**j * (j + .37)/9 for j in range(16)]),
                np.array([np.sin(j + .2) * 3 for j in range(16)])]
        for payload_bits in (1, 2):
            for width in (1, 4, 16):
                code = ShortenedPolarCode(payload_bits, 16, 8, width)
                for llr in llrs:
                    with self.subTest(payload_bits=payload_bits, width=width, llr=llr.tolist()):
                        expected, metrics = exhaustive_shortened_beam(code, llr)
                        actual, actual_metrics = code.decode_list(llr)
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_allclose(actual_metrics, metrics, atol=2e-13, rtol=1e-13)

    def test_actual_code_identity_noiseless_recovery_and_original_metrics(self):
        code = ShortenedPolarCode(87, 512, 16, 128)
        reference = PolarCode(87, 512, 16, 128)
        generator = code.encode(np.eye(87, dtype=np.uint8))
        np.testing.assert_array_equal(generator, reference.encode(np.eye(87, dtype=np.uint8)))
        np.testing.assert_array_equal(np.flatnonzero(~generator.any(axis=0)), [0])
        for payload in (np.zeros(87, dtype=np.uint8), np.arange(87, dtype=np.uint8) % 2):
            encoded = code.encode(payload)
            llr = 30. * (1. - 2. * encoded)
            llr[0] = -1000.
            before = llr.copy()
            candidates, metrics = code.decode_list(llr)
            np.testing.assert_array_equal(llr, before)
            self.assertTrue(any(np.array_equal(row, payload) for row in candidates))
            coded = code.encode(candidates)
            direct = np.logaddexp(0., -(1. - 2. * coded) * llr[None, :]).sum(axis=1)
            np.testing.assert_allclose(metrics, direct, atol=2e-10, rtol=1e-13)

    def test_constant_observation_changes_only_the_restored_common_metric(self):
        code = ShortenedPolarCode(2, 16, 8, 1024)
        llr = np.array([np.cos(j + .4) for j in range(16)])
        before = llr.copy()
        expected, metrics = code.decode_list(llr)
        self.assertEqual(len(expected), 4)
        for value in (-1000., 0., 1000.):
            changed = llr.copy(); changed[0] = value
            payload, updated = code.decode_list(changed)
            np.testing.assert_array_equal(payload, expected)
            np.testing.assert_allclose(updated - np.logaddexp(0., -value),
                metrics - np.logaddexp(0., -llr[0]), atol=2e-12, rtol=1e-13)
        np.testing.assert_array_equal(llr, before)

    def test_invalid_code_or_observation_is_explicit(self):
        for args in ((2, 8, 4, 4), (2, 8, 0, 4)):
            with self.assertRaisesRegex(ValueError, 'constant output'):
                ShortenedPolarCode(*args)
        code = ShortenedPolarCode(1, 16, 8, 4)
        for llr in (np.zeros(15), np.full(16, np.inf), np.full(16, np.nan)):
            with self.assertRaisesRegex(ValueError, 'finite LLR'):
                code.decode_list(llr)

    def test_zero_llr_tie_on_full_information_fixture(self):
        code = ShortenedPolarCode(8, 16, 8, 1)
        payloads, metrics = code.decode_list(np.zeros(16))
        np.testing.assert_array_equal(payloads, np.zeros((1, 8), dtype=np.uint8))
        np.testing.assert_allclose(metrics, [16 * np.log(2)], atol=5e-14, rtol=0.)


if __name__ == '__main__':
    unittest.main()
