"""Exact small controls for affine-coordinate pair trains and matched physical pair lists."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_pair_amplitude_large import build_train, coordinates, decode_coordinate, evaluate, train_candidates, xor_candidates


class AffinePairAmplitudeTests(unittest.TestCase):
    def setUp(self):
        self.code = PolarCode(4, 16, 4)
        self.keys = [integer(row) for row in self.code.encode(np.eye(4, dtype=np.uint8)).T]
        self.constraints = (((9, 1),), ((9, 0), (6, 1)))
        self.channels = np.random.default_rng(55120).normal(size=(16, 4))
        self.legal = [[w for w in range(16) if all((w & key).bit_count() % 2 == rhs for key, rhs in path)]
                      for path in self.constraints]

    def test_affine_coordinates_are_bijections_and_preserve_every_code_symbol(self):
        cells, free, keys, offsets, dimension = coordinates(self.keys, 4, self.constraints)
        for role in (0, 1):
            words = []
            for v in range(1 << len(free[role])):
                reduced = v << (dimension - len(free[role]))
                word = decode_coordinate(cells[role], free[role], reduced, dimension)
                words.append(word)
                coded = np.array([(key & reduced).bit_count() % 2 for key in keys[role]]) ^ offsets[role]
                np.testing.assert_array_equal(coded, self.code.encode(bits(word, 4)))
            self.assertEqual(sorted(words), self.legal[role])

    def test_exact_train_matches_uniform_affine_source_and_original_channels(self):
        engine, cells, free, meta = build_train(self.keys, 4, self.channels, self.constraints, 64, range(16))
        table, records = engine.table(), []
        for a, b in itertools.product(range(len(table)), repeat=2):
            if any(value & ((1 << (engine.b - len(free[role]))) - 1) for role, value in enumerate((a, b))):
                self.assertLess(abs(table[a, b]), 1e-14)
                continue
            pair = [decode_coordinate(cells[j], free[j], value, engine.b) for j, value in enumerate((a, b))]
            code = self.code.encode(np.array([bits(word, 4) for word in pair]))
            score = float(self.channels[np.arange(16), 2 * code[0] + code[1]].sum())
            records.append((a, b, score))
        normalizer = logsumexp([score for _, _, score in records])
        self.assertAlmostEqual(2 * engine.log_scale, normalizer - sum(map(len, free)) * math.log(2), places=11)
        for a, b, score in records:
            self.assertAlmostEqual(table[a, b] ** 2, math.exp(score - normalizer), places=12)
        self.assertEqual(meta['free_dimensions'], [3, 2])

    def test_exact_coordinate_schedules_and_physical_pair_ranking_agree(self):
        outputs = []
        for order in (list(range(16)), list(reversed(range(16)))):
            pairs, _ = train_candidates(self.keys, 4, self.channels, self.constraints, 64, order, 128)
            result = evaluate(self.code, self.channels, self.constraints, pairs, (self.legal[0][0], self.legal[1][0]))
            outputs.append(result)
            self.assertEqual(result['unique_pairs'], 32)
        self.assertEqual(outputs[0]['pairs'], outputs[1]['pairs'])
        np.testing.assert_array_equal(outputs[0]['log_weights'], outputs[1]['log_weights'])

    def test_xor_full_lists_cover_every_legal_pair_with_general_four_state_channels(self):
        pairs, _ = xor_candidates(self.code, self.channels, self.constraints, 16, 16)
        self.assertEqual(set(pairs), set(itertools.product(*self.legal)))

    def test_fixed_roles_have_no_spurious_free_dimension_or_source_factor(self):
        for both_fixed in (False, True):
            fixed = tuple((1 << j, (11 >> j) & 1) for j in range(4))
            constraints = (fixed, fixed if both_fixed else ())
            engine, _, free, _ = build_train(self.keys, 4, self.channels, constraints, 64, range(16))
            pairs, _ = train_candidates(self.keys, 4, self.channels, constraints, 64, range(16), 128)
            expected = {(11, 11)} if both_fixed else {(11, w) for w in range(16)}
            self.assertEqual(set(pairs), expected)
            self.assertEqual(len(free[0]), 0)
            scores = []
            for a, b in expected:
                code = self.code.encode(np.array([bits(a, 4), bits(b, 4)]))
                scores.append(self.channels[np.arange(16), 2 * code[0] + code[1]].sum())
            self.assertAlmostEqual(2 * engine.log_scale, logsumexp(scores) - math.log(len(expected)), places=11)

    def test_bounded_train_generates_only_legal_pairs_and_invalid_schedules_fail(self):
        for rank in (1, 2):
            pairs, _ = train_candidates(self.keys, 4, self.channels, self.constraints, rank, range(16), 8)
            self.assertLessEqual(len(pairs), 8)
            self.assertTrue(set(pairs) <= set(itertools.product(*self.legal)))
        with self.assertRaises(ValueError):
            build_train(self.keys, 4, self.channels, self.constraints, 2, [0] * 16)
        with self.assertRaises(ValueError):
            build_train(self.keys, 4, self.channels, (((1, 0), (1, 1)), ()), 2, range(16))


if __name__ == '__main__':
    unittest.main()
