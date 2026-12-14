"""Independent exact prefix enumeration and original-score checks for one nonlocal parity."""

from fractions import Fraction as Q
from itertools import product
import math
import unittest

import numpy as np

from baselines.polar import PolarCode, append_crc
from framework.polar_parity_scl import ParityPolarCode, _constituent_masses, _graded_f, _graded_g
from framework.polar_parity_scl import _normalize, _parity_product, _select


def transform(word):
    n = len(word)
    return tuple(sum(word[i] for i in range(n) if (i & j) == j) % 2 for j in range(n))


def rational_oracle(probabilities, check):
    n = len(probabilities)
    masses = [dict() for _ in range(n+1)]
    words = {}
    for u in product((0, 1), repeat=n):
        encoded = transform(u)
        weight = math.prod(p if bit == 0 else 1-p for p, bit in zip(probabilities, encoded, strict=True))
        grade = sum(h*bit for h, bit in zip(check, encoded, strict=True)) % 2
        words[u] = (weight, encoded, grade)
        for length in range(n+1):
            values = masses[length].setdefault(u[:length], [Q(0), Q(0)])
            values[grade] += weight
    return masses, words


def physical_factors(probabilities, check):
    factors = np.full((1, len(probabilities), 2, 2), -np.inf)
    for index, (p, h) in enumerate(zip(probabilities, check, strict=True)):
        factors[0, index, 0, 0] = math.log(p.numerator)-math.log(p.denominator)
        factors[0, index, 1, h] = math.log((1-p).numerator)-math.log((1-p).denominator)
    return factors


def leaf_message(factors, prefix):
    if factors.shape[1] == 1:
        return factors[0, 0]
    half = factors.shape[1]//2
    a, b = factors[:, :half], factors[:, half:]
    if len(prefix) < half:
        return leaf_message(_graded_f(a, b), prefix)
    left = np.array([transform(prefix[:half])], dtype=np.uint8)
    return leaf_message(_graded_g(a, b, left), prefix[half:])


def rational_beam(code, probabilities):
    masses, words = rational_oracle(probabilities, code.parity_check.tolist())
    prefixes = [()]
    for index in range(code.n):
        choices = (0,) if code.frozen[index] else (0, 1)
        candidates = [prefix+(bit,) for prefix in prefixes for bit in choices]
        candidates = [prefix for prefix in candidates if masses[index+1][prefix][0]]
        if not code.frozen[index]:
            candidates.sort(key=lambda prefix: -masses[index+1][prefix][0])
            candidates = candidates[:code.list_size]
        prefixes = candidates
    data = np.array(prefixes, dtype=np.uint8).reshape(-1, code.n)[:, code.information]
    payloads = data[:, :code.payload_bits]
    valid = np.all(append_crc(payloads, code.crc_bits) == data, axis=1)
    chosen = [(payloads[i], words[prefixes[i]][0]) for i in np.flatnonzero(valid)]
    chosen.sort(key=lambda row: -row[1])
    return (np.array([row[0] for row in chosen], dtype=np.uint8).reshape(-1, code.payload_bits),
            np.array([math.log(row[1].denominator)-math.log(row[1].numerator) for row in chosen]))


class ParitySCLTest(unittest.TestCase):
    def test_every_small_prefix_in_both_grades_matches_independent_exact_masses(self):
        for n in (2, 4, 8):
            probabilities = tuple(Q(i+2, 2*i+7) for i in range(n))
            checks = list(product((0, 1), repeat=n)) if n < 8 else [(0,)*8, (1,)*8, (0, 0, 1, 1, 0, 1, 1, 0)]
            for check in checks:
                factors = physical_factors(probabilities, check)
                masses, _ = rational_oracle(probabilities, check)
                for length in range(n):
                    for prefix in masses[length]:
                        actual = leaf_message(factors, prefix)
                        expected = np.full((2, 2), -np.inf)
                        for bit, grade in product((0, 1), repeat=2):
                            value = masses[length+1][prefix+(bit,)][grade]
                            if value:
                                expected[bit, grade] = math.log(value.numerator)-math.log(value.denominator)
                        expected -= np.max(expected)
                        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
                        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-14)
                        shifted = factors + np.arange(n)[None, :, None, None]*17.125
                        np.testing.assert_allclose(leaf_message(shifted, prefix), actual, atol=2e-13, rtol=2e-14)

    def test_finite_lists_match_exact_rational_prefix_beam_with_future_frozen_check(self):
        probabilities = (Q(2, 3), Q(1, 4), Q(5, 6), Q(1, 8), Q(11, 12), Q(1, 14), Q(17, 18), Q(1, 20))
        llr = np.array([math.log(p/(1-p)) for p in probabilities])
        for payload_bits, crc_bits, check in ((4, 0, 4), (2, 4, 1)):
            for width in (1, 2, 4, 16):
                code = ParityPolarCode(payload_bits, 8, crc_bits, width, check_index=check)
                expected, expected_metrics = rational_beam(code, probabilities)
                actual, metrics = code.decode_list(llr)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_allclose(metrics, expected_metrics, atol=4e-13, rtol=2e-14)

    def test_balanced_parity_product_and_constituents_keep_odd_grade_pairs(self):
        for n in range(9):
            pairs = [(Q(j+1, j+3), Q(2, j+3)) for j in range(n)]
            expected = [Q(1), Q(0)]
            for p, q in pairs:
                expected = [expected[0]*p+expected[1]*q, expected[0]*q+expected[1]*p]
            logs = np.array([[math.log(float(v)) for v in pair] for pair in pairs]).reshape(n, 2)
            actual = _parity_product(logs)
            target = [math.log(float(v)) if v else -np.inf for v in expected]
            np.testing.assert_allclose(actual, target, atol=2e-14, rtol=2e-14)
        factors = physical_factors((Q(1, 5), Q(1, 5)), (1, 1))
        denominator, numerators = _constituent_masses(factors)
        np.testing.assert_allclose(np.exp(denominator), [17/25], atol=1e-15)
        np.testing.assert_allclose(np.exp(numerators), [[1/25, 16/25]], atol=1e-15)
        # Each parent keeps its own denominator and accumulated path metric.
        parents = np.concatenate((factors, physical_factors((Q(2, 5), Q(3, 5)), (1, 1))))
        d, num = _constituent_masses(parents)
        origins, bits, costs = _select(np.array([3., .25]), d, num, False, 3)
        direct = np.array([3., .25])[:, None] + d[:, None] - num
        expected = np.argsort(direct.ravel(), kind='stable')[:3]
        np.testing.assert_array_equal(origins, expected//2)
        np.testing.assert_array_equal(bits, expected % 2)
        np.testing.assert_allclose(costs, direct.ravel()[expected], atol=1e-15)

    def test_structural_nulls_and_declared_equal_score_order_are_explicit(self):
        null = np.full((2, 3, 2, 2), -np.inf)
        self.assertTrue(np.isneginf(_normalize(null)).all())
        parents, bits, costs = _select(np.array([3., 4., 5.]), np.array([-np.inf, -2., 0.]),
            np.array([[-np.inf, -np.inf], [-np.inf, -2.], [0., -np.inf]]), False, 8)
        np.testing.assert_array_equal(parents, [1, 2])
        np.testing.assert_array_equal(bits, [1, 0])
        np.testing.assert_array_equal(costs, [4., 5.])
        parents, bits, costs = _select(np.zeros(3), np.zeros(3), np.zeros((3, 2)), False, 4)
        np.testing.assert_array_equal(parents, [0, 0, 1, 1])
        np.testing.assert_array_equal(bits, [0, 1, 0, 1])
        np.testing.assert_array_equal(costs, np.zeros(4))
        for width in (1, 4, 16):
            code = ParityPolarCode(4, 8, 0, width, check_index=4)
            outputs, metrics = code.decode_list(np.zeros(8))
            again, again_metrics = code.decode_list(np.zeros(8))
            np.testing.assert_array_equal(outputs, again)
            np.testing.assert_array_equal(metrics, again_metrics)
            np.testing.assert_allclose(metrics, np.full(len(outputs), 8*np.log(2)), atol=3e-14, rtol=0.)
            self.assertEqual(len({tuple(word) for word in outputs}), len(outputs))

    def test_rare_parity_mass_does_not_underflow_and_metrics_restore_original_observations(self):
        code = ParityPolarCode(1, 2, 0, 2, check_index=0)
        for llr in (np.array([1000., -1000.]), np.array([1000., -999.]), np.array([1e6, -1e6])):
            candidates, metrics = code.decode_list(llr)
            self.assertEqual({tuple(word) for word in candidates}, {(0,), (1,)})
            coded = code.encode(candidates)
            original = np.logaddexp(0., -(1.-2.*coded)*llr).sum(axis=1)
            np.testing.assert_allclose(metrics, original, atol=2e-9, rtol=2e-14)
            independent_root = np.logaddexp.reduce(-original)
            self.assertAlmostEqual(code.last_metadata['root_log_mass'], independent_root, delta=2e-9)
            self.assertTrue(np.isfinite(code.last_metadata['root_log_mass']))
            self.assertLess(code.last_metadata['root_log_mass'], -990.)

    def test_wide_small_crc_codes_return_exact_legal_support_and_direct_full_scores(self):
        for payload_bits, crc_bits, check in ((2, 4, 10), (3, 8, 8)):
            code = ParityPolarCode(payload_bits, 16, crc_bits, 1 << (payload_bits+crc_bits), check_index=check)
            payloads = np.array(list(product((0, 1), repeat=payload_bits)), dtype=np.uint8)
            encoded = code.encode(payloads)
            llr = np.sin(np.arange(16)+.37)*3.1 + np.arange(16)*.007
            direct = np.logaddexp(0., -(1.-2.*encoded)*llr).sum(axis=1)
            order = np.argsort(direct, kind='stable')
            actual, metrics = code.decode_list(llr)
            np.testing.assert_array_equal(actual, payloads[order])
            np.testing.assert_allclose(metrics, direct[order], atol=8e-13, rtol=2e-14)

    def test_actual_encoder_check_noiseless_recovery_metadata_and_input_immutability(self):
        code = ParityPolarCode(87, 512, 16, 128)
        reference = PolarCode(87, 512, 16, 128)
        np.testing.assert_array_equal(code.parity_support, [399, 415, 431, 447, 463, 479, 495, 511])
        basis = np.eye(87, dtype=np.uint8)
        np.testing.assert_array_equal(code.encode(basis), reference.encode(basis))
        np.testing.assert_array_equal(code.encode(basis)[:, code.parity_support].sum(axis=1) % 2, np.zeros(87))
        for payload in (np.zeros(87, dtype=np.uint8), np.arange(87, dtype=np.uint8) % 2):
            llr = 25.*(1.-2.*code.encode(payload))
            before = llr.copy()
            actual, metrics = code.decode_list(llr)
            self.assertTrue(any(np.array_equal(word, payload) for word in actual))
            direct = np.logaddexp(0., -(1.-2.*code.encode(actual))*llr).sum(axis=1)
            np.testing.assert_allclose(metrics, direct, atol=2e-10, rtol=2e-13)
            np.testing.assert_array_equal(llr, before)
            self.assertEqual(len({tuple(word) for word in actual}), len(actual))
            stats = code.last_metadata
            self.assertEqual(stats['returned_candidates'], len(actual))
            self.assertEqual(stats['check_index'], 399)
            self.assertLessEqual(stats['maximum_paths'], 128)
            self.assertEqual(stats['normalized_factors'], stats['f_factor_updates']+stats['g_factor_updates'])
            self.assertGreater(stats['rate_zero_nodes'], 0)
            self.assertGreater(stats['repetition_nodes'], 0)

    def test_invalid_check_input_and_numerical_range_fail_without_fallback(self):
        for index in (-1, 8, 3, 4.5, True):
            with self.assertRaisesRegex(ValueError, 'check index'):
                ParityPolarCode(4, 8, 0, 2, check_index=index)
        code = ParityPolarCode(4, 8, 0, 2, check_index=4)
        for llr in (np.zeros(7), np.full(8, np.nan), np.full(8, np.inf)):
            with self.assertRaisesRegex(ValueError, 'finite LLR'):
                code.decode_list(llr)
        with self.assertRaisesRegex(ValueError, 'safe accumulated'):
            code.decode_list(np.full(8, np.finfo(np.float64).max))


if __name__ == '__main__':
    unittest.main()
