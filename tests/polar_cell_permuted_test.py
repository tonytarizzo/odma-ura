"""Exact subspace and physical likelihood checks for equivalent polar search orders."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_scl
from diagnose_cell_permuted import axis_orders, crc_timing_audit, input_plan, subspace_scl


class PermutedCellTests(unittest.TestCase):
    def test_all_orders_preserve_exact_affine_code_and_likelihood(self):
        code = PolarCode(5, 16, 4)
        rng = np.random.default_rng(7305)
        llr = rng.normal(size=16)
        for constraints in ((), ((9, 1), (6, 0)), ((16, 1), (8, 0), (4, 1), (2, 0), (1, 1))):
            ids = [v for v in range(32) if all(((v & q).bit_count() & 1) == rhs for q, rhs in constraints)]
            payloads = np.array([bits(v, 5) for v in ids])
            signs = 1 - 2 * code.encode(payloads).astype(int)
            exact = dict(zip(ids, np.logaddexp(0., -signs * llr).sum(axis=1)))
            for axes in axis_orders(16):
                words, metrics, meta = subspace_scl(code, llr, input_plan(code, constraints, axes), 32)
                self.assertEqual(set(map(integer, words)), set(ids))
                for word, metric in zip(words, metrics):
                    self.assertAlmostEqual(metric, exact[integer(word)], places=11)
                self.assertAlmostEqual(meta['log_mass_lower'], logsumexp(-np.array(list(exact.values()))), places=11)
                self.assertTrue(meta['complete'])

    def test_native_order_matches_existing_affine_scl_and_bounds_cover_exact(self):
        code = PolarCode(6, 32, 8)
        llr = np.random.default_rng(7346).normal(size=32)
        constraints = ((23, 1),)
        expected, metrics, _ = affine_scl(code, llr, constraints, 4)
        actual, actual_metrics, _ = subspace_scl(code, llr, input_plan(code, constraints), 4)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(actual_metrics, metrics, atol=1e-11)
        words = np.array([bits(v, 6) for v in range(64) if (v & 23).bit_count() & 1])
        exact = float(logsumexp(-np.logaddexp(0., -(1 - 2 * code.encode(words).astype(int)) * llr).sum(1)))
        for axes in axis_orders(code.n):
            _, _, meta = subspace_scl(code, llr, input_plan(code, constraints, axes), 4)
            self.assertLessEqual(meta['log_mass_lower'], exact + 1e-11)
            self.assertGreaterEqual(meta['log_mass_upper'], exact - 1e-11)

    def test_large_permuted_execution_preserves_original_code(self):
        code = PolarCode(87, 512, 16)
        target = np.random.default_rng(7416).integers(0, 2, 87, dtype=np.uint8)
        value = integer(target)
        constraints = ((19, (value & 19).bit_count() & 1),)
        llr = 20 * (1 - 2 * code.encode(target).astype(int))
        words, _, meta = subspace_scl(code, llr, input_plan(code, constraints, tuple(reversed(range(9)))), 4)
        self.assertIn(value, list(map(integer, words)))
        self.assertEqual(meta['free_bits'], 86)

    def test_dual_check_weight_bounds_first_visible_equation(self):
        code = PolarCode(5, 16, 4)
        minimum = crc_timing_audit(code)['minimum_check_weight']
        for axes in axis_orders(code.n):
            profile = input_plan(code, axes=axes)['check_profile']
            first = next(j + 1 for j, value in enumerate(profile) if value)
            self.assertGreaterEqual(first, minimum)


if __name__ == '__main__':
    unittest.main()
