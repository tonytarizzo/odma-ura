"""Independent small-code and original-waveform checks for the bounded integer reference."""

from pathlib import Path
import sys
import importlib.util
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_integer import adaptive_cell_lp, assignment, integral_graph, output_checks, parity_cut, solve_cell


class IntegralCellTests(unittest.TestCase):
    def test_circuit_feasibility_is_original_affine_code(self):
        code = PolarCode(6, 32, 8)
        constraints = ((23, 1), (40, 0))
        graph = integral_graph(code, constraints)
        for word in range(64):
            value = assignment(code, bits(word, 6), graph)
            feasible = (np.all(graph['matrix'] @ value <= graph['upper'])
                        and np.all(value >= graph['lower_bounds']) and np.all(value <= graph['upper_bounds']))
            self.assertEqual(feasible, all((word & q).bit_count() % 2 == r for q, r in constraints))

    def test_optimum_bounds_and_excluded_list_match_enumeration(self):
        code = PolarCode(6, 32, 8)
        llr = np.random.default_rng(5194).normal(size=32)
        constraints = ((23, 1), (40, 0))
        words = [v for v in range(64) if all((v & q).bit_count() % 2 == r for q, r in constraints)]
        signs = 1 - 2 * code.encode(np.array([bits(v, 6) for v in words])).astype(int)
        weights = -np.logaddexp(0., -signs * llr).sum(1)
        order = [words[j] for j in np.argsort(-weights)]
        excluded = []
        for target in order[:3]:
            result = solve_cell(code, llr, constraints, incumbents=words, excluded=excluded)
            self.assertTrue(result['optimal'])
            self.assertEqual(result['best_payload'], target)
            self.assertAlmostEqual(result['best_log_leaf'], weights[words.index(target)], places=9)
            self.assertAlmostEqual(result['max_log_leaf_upper'], result['best_log_leaf'], places=9)
            excluded.append(target)

    def test_singleton_empty_complement_and_bad_constraints(self):
        code = PolarCode(3, 8, 4)
        constraints = ((4, 1), (2, 0), (1, 1))
        result = solve_cell(code, np.arange(8), constraints)
        self.assertEqual(result['best_payload'], 5)
        self.assertTrue(solve_cell(code, np.arange(8), constraints, excluded=(5,))['infeasible'])
        with self.assertRaises(ValueError):
            integral_graph(code, ((3, 1), (3, 0)))

    def test_large_strong_signal_without_payload_enumeration(self):
        code = PolarCode(87, 512, 16)
        payload = np.random.default_rng(5187).integers(0, 2, 87, dtype=np.uint8)
        word = integer(payload)
        result = solve_cell(code, 20 * (1 - 2 * code.encode(payload).astype(int)), ((19, (word & 19).bit_count() % 2),))
        self.assertTrue(result['optimal'])
        self.assertEqual(result['best_payload'], word)

    def test_affine_output_cuts_preserve_all_legal_words(self):
        code = PolarCode(6, 32, 8)
        constraints = ((23, 1), (40, 0))
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        words = [v for v in range(64) if all((v & q).bit_count() % 2 == r for q, r in constraints)]
        encoded = code.encode(np.array([bits(v, 6) for v in words]))
        rng = np.random.default_rng(5226)
        for _ in range(10):
            values = rng.random(32)
            for check, rhs in output_checks(keys, constraints, rng.permutation(32)):
                indices, signs, limit, _ = parity_cut(values, check, rhs)
                self.assertTrue(np.all(encoded[:, indices].sum(1) % 2 == rhs))
                self.assertTrue(np.all(encoded[:, indices] @ signs <= limit))

    def test_adaptive_lp_bound_covers_exact_maximum(self):
        code = PolarCode(6, 32, 8)
        llr = np.random.default_rng(5234).normal(size=32)
        constraints = ((23, 1), (40, 0))
        exact = solve_cell(code, llr, constraints)
        result = adaptive_cell_lp(code, llr, constraints)
        self.assertGreaterEqual(result['max_log_leaf_upper'] + 1e-8, exact['best_log_leaf'])
        bounds = [row['max_log_leaf_upper'] for row in result['history'] if 'max_log_leaf_upper' in row]
        self.assertTrue(all(right <= left + 1e-8 for left, right in zip(bounds, bounds[1:])))

    def test_large_output_check_masks_do_not_overflow_machine_integers(self):
        code = PolarCode(87, 512, 16)
        rng = np.random.default_rng(5257)
        words = rng.integers(0, 2, (16, 87), dtype=np.uint8)
        words[:, -1] = words[:, -2] ^ words[:, -5] ^ 1
        encoded = code.encode(words)
        keys = [integer(row) for row in code.encode(np.eye(87, dtype=np.uint8)).T]
        checks = output_checks(keys, ((19, 1),), rng.permutation(512))
        self.assertEqual(len(checks), 426)
        self.assertTrue(any(mask.bit_length() == 512 for mask, _ in checks))
        for mask, rhs in checks:
            indices = [j for j in range(512) if mask >> j & 1]
            self.assertTrue(np.all(encoded[:, indices].sum(1) % 2 == rhs))

    @unittest.skipUnless(importlib.util.find_spec('highspy'), 'Run with uv --with highspy for the explicit warm-start control')
    def test_warm_start_and_disabled_presolve_preserve_optimum(self):
        code = PolarCode(6, 32, 8)
        llr = np.random.default_rng(5194).normal(size=32)
        constraints = ((23, 1), (40, 0))
        reference = solve_cell(code, llr, constraints)
        incumbent = next(v for v in range(64) if all((v & q).bit_count() % 2 == r for q, r in constraints))
        for presolve in (True, False):
            actual = solve_cell(code, llr, constraints, incumbents=(incumbent,), engine='highs-start', presolve=presolve)
            self.assertTrue(actual['optimal'])
            self.assertEqual(actual['best_payload'], reference['best_payload'])
            self.assertAlmostEqual(actual['best_log_leaf'], reference['best_log_leaf'], places=9)


if __name__ == '__main__':
    unittest.main()
