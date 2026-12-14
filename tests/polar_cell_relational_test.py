"""Independent finite checks for joint affine pair search, source volumes and pruning bounds."""

import itertools
from collections import Counter
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_relational import (PairCell, canonical_factor, cell_query, conditional_readout, dependency_blocks,
                                     constituent_dependency_bound, dependency_bound, projected_block, root_cell, search,
                                     shared_dependency_bound, symbol_information)
from diagnose_cell_trellis import PairMaxTrellis


def instance(b=3, n=8):
    code = PolarCode(b, n, 4)
    keys = [integer(row) for row in code.encode(np.eye(b, dtype=np.uint8)).T]
    channels = np.random.default_rng(7161).normal(size=(n, 4))
    channels -= logsumexp(channels, axis=1, keepdims=True)
    return code, keys, channels


def exhaustive(code, channels, cell):
    values = [v for v in range(1 << (2 * code.payload_bits)) if cell.contains(v)]
    b = code.payload_bits
    pairs = [(v >> b, v & ((1 << b) - 1)) for v in values]
    coded = code.encode(np.array([[bits(u, b), bits(v, b)] for u, v in pairs]))
    logs = channels[np.arange(code.n)[None], (coded[:, 0] << 1) | coded[:, 1]].sum(1)
    return pairs, logs


class RelationalCellTests(unittest.TestCase):
    def test_constituent_join_preserves_joint_code_and_affine_source_restrictions(self):
        constituent_keys = [1, 2, 4, 7]
        g = np.zeros((4, 8, 4), dtype=np.uint8)
        for bit in range(4):
            g[3-bit, 3] = [(key >> bit) & 1 for key in constituent_keys]
            g[3-bit, 4] = (8 >> bit) & 1
        for width in (1, 2, 4):
            for start in range(0, 8, 2 * width):g[:, start:start+width] ^= g[:, start+width:start+2*width]
        keys = [integer(row) for row in g.reshape(4, 32).T]
        words = np.array([[(v & key).bit_count() % 2 for key in keys] for v in range(16)])
        channels = np.random.default_rng(7164).normal(size=(32, 4))
        root = root_cell(keys, 4, ((), ()))
        engine = PairMaxTrellis(constituent_keys, order=[0, 2, 1, 3])
        fixed = root.split(8 << 4, 1)
        cells = [root, fixed, fixed.split((3 << 4) | 5, 1)]
        previous = np.inf
        for cell in cells:
            found = constituent_dependency_bound(cell, channels, engine)
            expected = np.full((4, 4, 4), -np.inf)
            scores = []; repeats = 0
            for a, b in itertools.product(range(16), repeat=2):
                if not cell.contains((a << 4) | b):continue
                repeats += a == b
                symbols = 2 * words[a] + words[b]
                scores.append(float(channels[np.arange(32), symbols].sum()))
                shared = 2 * ((a >> 3) & 1) + ((b >> 3) & 1)
                for j, key in enumerate(constituent_keys):
                    symbol = 2 * ((a & key).bit_count() % 2) + ((b & key).bit_count() % 2)
                    block = np.arange(j, 32, 4)
                    expected[shared, j, symbol] = max(expected[shared, j, symbol], channels[block, symbols[block]].sum())
            np.testing.assert_allclose(found['tables'], expected, atol=1e-12)
            self.assertGreaterEqual(found['upper'] + 1e-12, max(scores))
            self.assertLessEqual(found['upper'], found['shared_upper'] + 1e-12)
            self.assertLessEqual(found['upper'], previous + 1e-12)
            previous = found['upper']
            if cell is root:
                self.assertEqual(repeats, 16)
                self.assertAlmostEqual(found['upper'], max(scores), places=12)
            else:
                self.assertEqual(found['sector_upper'][:2], [None, None])

    def test_shared_maximum_enforces_global_agreement_before_selecting_a_value(self):
        cell = PairCell((1, 3, 1, 5), (0, 0, 0, 0), ((0, 0),) * 4, 7)
        channels = np.array([[a, a, -a, -a] for a in (2., .3, -1., .4)])
        separate = dependency_bound(cell, channels, [[0, 1], [2, 3]])
        joined = shared_dependency_bound(cell, channels, [[0, 1], [2, 3]], [1])
        self.assertAlmostEqual(separate['upper'], 3.7)
        self.assertAlmostEqual(joined['upper'], 1.7)
        self.assertAlmostEqual(joined['separate_upper'], separate['upper'])
        self.assertEqual(joined['work']['entries'], separate['work']['entries'])
        self.assertEqual(joined['work']['factor_evaluations'], separate['work']['factor_evaluations'])
        np.testing.assert_allclose(joined['sector_upper'], [1.7, -.3], atol=1e-12)

    def test_shared_pair_sectors_match_exhaustive_physical_maxima_with_repeats(self):
        keys, blocks = [1, 3, 1, 5], [[0, 1], [2, 3]]
        channels = -.5 * (np.array([1.7, -.2, -1.8, .8])[:, None] - np.array([2., 0., 0., -2.])) ** 2
        root = root_cell(keys, 3, ((), ()))
        forms = [1 << 3, 1]
        cells = [root, root.split((1 << 3) | 1, 1), root_cell(keys, 3, (((3, 1),), ()))]
        for cell in cells:
            bound = shared_dependency_bound(cell, channels, blocks, forms)
            observed = [[] for _ in range(4)]
            repeats = 0
            for x in range(64):
                if not cell.contains(x):
                    continue
                a, b = x >> 3, x & 7
                repeats += a == b
                symbols = [2 * ((a & key).bit_count() % 2) + ((b & key).bit_count() % 2) for key in keys]
                observed[(a & 1) + 2 * (b & 1)].append(float(channels[np.arange(4), symbols].sum()))
            for actual, expected in zip(bound['sector_upper'], observed):
                if expected:
                    self.assertAlmostEqual(actual, max(expected), places=12)
                else:
                    self.assertIsNone(actual)
            self.assertLessEqual(bound['upper'], bound['separate_upper'] + 1e-12)
            if cell is root:
                self.assertEqual(repeats, 8)

    def test_dependent_shared_forms_and_fully_fixed_cells_keep_only_legal_sectors(self):
        keys, blocks = [1, 3, 1, 5], [[0, 1], [2, 3]]
        channels = np.random.default_rng(7162).normal(size=(4, 4))
        root = root_cell(keys, 3, ((), ()))
        forms = [8, 1, 9]
        joined = shared_dependency_bound(root, channels, blocks, forms)
        self.assertEqual([i for i, v in enumerate(joined['sector_upper']) if v is not None], [0, 3, 5, 6])
        cell = root
        for j in reversed(range(6)):
            cell = cell.split(1 << j, (17 >> j) & 1)
        fixed = shared_dependency_bound(cell, channels, blocks, forms)
        self.assertEqual([i for i, v in enumerate(fixed['sector_upper']) if v is not None], [6])
        self.assertAlmostEqual(fixed['upper'], dependency_bound(cell, channels, blocks)['upper'], places=12)

    def test_exact_block_images_and_uniform_fibers_match_original_encoder(self):
        code, keys, channels = instance(4, 16)
        root = root_cell(keys, 4, (((3, 1),), ((5, 0),)))
        cross = next(a ^ b for a, b in zip(root.first, root.second) if a ^ b)
        for cell in (root, root.split(cross, 0), root.split(cross, 1)):
            pairs, _ = exhaustive(code, channels, cell)
            coded = code.encode(np.array([[bits(u, 4), bits(v, 4)] for u, v in pairs]))
            for block in ([0], [1, 3, 5], list(range(16))):
                image, values, meta = projected_block(cell, channels, block)
                symbols = (coded[:, 0] << 1) | coded[:, 1]
                packed = [sum(int(s[i]) << (2 * j) for j, i in enumerate(block)) for s in symbols]
                histogram = Counter(packed)
                self.assertEqual(set(map(int, image)), set(histogram))
                self.assertEqual(set(histogram.values()), {len(pairs) // (1 << meta['rank'])})
                physical = {v: float(channels[block, symbols[j, block]].sum()) for j, v in enumerate(packed)}
                np.testing.assert_allclose(values, [physical[int(v)] for v in image], atol=1e-13)

    def test_component_upper_bounds_refine_monotonically_without_losing_source_points(self):
        code, keys, channels = instance(4, 16)
        root = root_cell(keys, 4, ((), ()))
        singleton = [[j] for j in range(16)]
        pairs = [list(range(j, j + 2)) for j in range(0, 16, 2)]
        frontier = [root]
        for depth in range(4):
            children = []
            for cell in frontier:
                legal, logs = exhaustive(code, channels, cell)
                lower_order = dependency_bound(cell, channels, singleton)['upper']
                bound = dependency_bound(cell, channels, pairs)['upper']
                exact = dependency_bound(cell, channels, [list(range(16))])['upper']
                self.assertLessEqual(float(logs.max()), bound + 1e-12)
                self.assertLessEqual(bound, lower_order + 1e-12)
                self.assertAlmostEqual(exact, float(logs.max()), places=12)
                self.assertLessEqual(float(logsumexp(logs)), bound + math.log(len(legal)) + 1e-12)
                key = cell_query(cell, channels)['key']
                for value in (0, 1):
                    child = cell.split(key, value)
                    self.assertLessEqual(dependency_bound(child, channels, pairs)['upper'], bound + 1e-12)
                    children.append(child)
            frontier = children
        self.assertEqual(sum(1 << cell.free.bit_count() for cell in frontier), 256)
        self.assertTrue(all(sum(cell.contains(v) for cell in frontier) == 1 for v in range(256)))

    def test_exact_whole_image_keeps_ordered_repeats_and_count_weights(self):
        code, keys, channels = instance(3, 8)
        root = root_cell(keys, 3, ((), ()))
        states, logs, meta = projected_block(root, channels, list(range(8)))
        pairs, physical = exhaustive(code, channels, root)
        self.assertEqual(meta['rank'], 6)
        self.assertEqual(len(states), 64)
        self.assertEqual(sum(u == v for u, v in pairs), 8)
        self.assertAlmostEqual(float(logsumexp(logs)), float(logsumexp(physical)), places=12)
        counts = Counter(tuple(sorted(pair)) for pair in pairs)
        self.assertTrue(all(n == (1 if pair[0] == pair[1] else 2) for pair, n in counts.items()))

    def test_dependency_components_and_large_masks(self):
        blocks, meta = dependency_blocks([0, 1, 2, 3, 8, 16, 8])
        self.assertEqual(blocks, [[0], [1, 2, 3], [4, 6], [5]])
        self.assertEqual(meta['short_checks'], 1)
        cell = PairCell((1 << 150, (1 << 150) | 3), (2, 1), ((1, 0), (0, 1)), (1 << 150) | 3)
        channels = np.arange(8).reshape(2, 4)
        states, values, meta = projected_block(cell, channels, [0, 1])
        direct = {}
        for high, low in itertools.product(range(2), range(4)):
            x = (high << 150) | low
            symbols = [2 * (pa ^ ((a & x).bit_count() % 2)) + (pb ^ ((b & x).bit_count() % 2))
                       for a, b, (pa, pb) in zip(cell.first, cell.second, cell.phases)]
            direct[symbols[0] | (symbols[1] << 2)] = sum(channels[i, s] for i, s in enumerate(symbols))
        self.assertEqual(set(map(int, states)), set(direct))
        np.testing.assert_array_equal(values, [direct[int(s)] for s in states])
        with self.assertRaisesRegex(ValueError, 'exceeds cap'):
            projected_block(cell, channels, [0, 1], rank_cap=2)
        with self.assertRaisesRegex(ValueError, 'partition'):
            dependency_bound(cell, channels, [[0], [0, 1]])

    def test_canonical_factor_basis_and_masks_preserve_all_values(self):
        for a, b in itertools.product(range(16), repeat=2):
            (u, v), ma, mb = canonical_factor(a, b)
            for word in range(16):
                x = 2 * ((u & word).bit_count() % 2) + ((v & word).bit_count() % 2)
                self.assertEqual((ma & x).bit_count() % 2, (a & word).bit_count() % 2)
                self.assertEqual((mb & x).bit_count() % 2, (b & word).bit_count() % 2)
            self.assertEqual((u, v), canonical_factor(b, a)[0])
            if a and b and a != b:
                self.assertEqual((u, v), canonical_factor(a, a ^ b)[0])

    def test_affine_root_and_cross_split_preserve_exact_uniform_volumes(self):
        code, keys, channels = instance(4, 16)
        constraints = (((9, 1), (6, 0)), ((9, 0), (3, 1)))
        root = root_cell(keys, 4, constraints)
        expected = [(u, v) for u, v in itertools.product(range(16), repeat=2)
                    if all((w & q).bit_count() % 2 == r for w, path in zip((u, v), constraints) for q, r in path)]
        actual, logs = exhaustive(code, channels, root)
        self.assertEqual(set(actual), set(expected)); self.assertEqual(len(actual), 1 << root.free.bit_count())
        query = cell_query(root, channels)
        child_masses = []
        for value in (0, 1):
            child = root.split(query['key'], value); pairs, child_logs = exhaustive(code, channels, child)
            self.assertEqual(2 * len(pairs), len(actual))
            child_masses.append(logsumexp(child_logs) - math.log(len(actual)))
        self.assertAlmostEqual(logsumexp(child_masses), logsumexp(logs) - math.log(len(actual)), places=12)

    def test_jensen_and_factor_maximum_bound_exact_group_evidence(self):
        code, keys, channels = instance(4, 16)
        cell = root_cell(keys, 4, ((), ()))
        for depth in range(9):
            pairs, logs = exhaustive(code, channels, cell); info = cell_query(cell, channels)
            exact = logsumexp(logs) - math.log(len(pairs))
            self.assertLessEqual(info['lower'], exact + 1e-12)
            self.assertGreaterEqual(info['upper'], exact - 1e-12)
            self.assertAlmostEqual(info['lower'], float(logs.mean()), places=12)
            if depth < 8:
                cell = cell.split(info['key'], depth % 2)
        self.assertAlmostEqual(info['guide'], exact, places=12)

    def test_unpruned_search_matches_every_physical_pair_in_both_coordinate_families(self):
        code, keys, channels = instance()
        constraints = (((3, 1),), ((5, 0),))
        pairs, logs = exhaustive(code, channels, root_cell(keys, 3, constraints))
        expected = dict(zip(pairs, logs))
        for mode in ('individual', 'relational'):
            result = search(channels, keys, 3, constraints, width=64, mode=mode)
            self.assertTrue(result['complete']); self.assertEqual(set(map(tuple, result['pairs'])), set(expected))
            for pair, value in zip(result['pairs'], result['log_weights']):
                self.assertAlmostEqual(value, expected[tuple(pair)], places=12)
            exact = logsumexp(logs) - math.log(len(pairs))
            for key in ('listed_log_mean', 'log_mean_lower', 'log_mean_upper'):
                self.assertAlmostEqual(result[key], exact, places=12)

    def test_pruned_partition_bounds_cover_all_omitted_pairs(self):
        code, keys, channels = instance(4, 16)
        _, logs = exhaustive(code, channels, root_cell(keys, 4, ((), ())))
        exact = logsumexp(logs) - 8 * math.log(2)
        for mode in ('individual', 'relational'):
            result = search(channels, keys, 4, ((), ()), width=3, mode=mode)
            self.assertLessEqual(result['log_mean_lower'], exact + 1e-12)
            self.assertLessEqual(result['listed_log_mean'], exact + 1e-12)
            self.assertGreaterEqual(result['log_mean_upper'], exact - 1e-12)
            self.assertGreater(result['work']['discarded_cells'], 0)

    def test_factor_guide_is_not_exact_for_distinct_dependent_spans(self):
        cell = PairCell((1, 2, 3), (0, 0, 0), ((0, 0),) * 3, 3)
        channels = np.tile([1., 1., -1., -1.], (3, 1))
        info = cell_query(cell, channels)
        exact = logsumexp([3., -1., -1., -1.]) - math.log(4)
        self.assertGreater(abs(info['guide'] - exact), .2)
        children = [cell_query(cell.split(info['key'], v), channels)['guide'] for v in (0, 1)]
        self.assertGreater(abs(logsumexp(children) - math.log(2) - info['guide']), .2)
        repeated = PairCell((1, 1), (0, 0), ((0, 0),) * 2, 1)
        merged = cell_query(repeated, channels[:2])
        self.assertEqual(merged['blocks'], 1)
        self.assertAlmostEqual(merged['guide'], math.log(math.cosh(2)), places=12)

    def test_truth_observer_never_changes_proposals_scores_or_work(self):
        code, keys, channels = instance(4, 16)
        plain = search(channels, keys, 4, ((), ()), width=3)
        observed = search(channels, keys, 4, ((), ()), width=3, observer_pair=(4, 9))
        for key in ('pairs', 'log_weights', 'work', 'log_mean_lower', 'log_mean_upper'):
            self.assertEqual(plain[key], observed[key])

    def test_large_cross_parity_cancellation_and_capped_search_need_no_alphabet(self):
        code = PolarCode(87, 512, 16)
        keys = [integer(row) for row in code.encode(np.eye(87, dtype=np.uint8)).T]
        root = root_cell(keys, 87, ((), ()))
        j = next(j for j, key in enumerate(keys) if key)
        cross = (keys[j] << 87) | keys[j]; child = root.split(cross, 1)
        self.assertEqual(child.first[j], child.second[j])
        self.assertEqual(child.phases[j][0] ^ child.phases[j][1], 1)
        channels = np.tile([-2., 0., 0., -2.], (512, 1))
        result = search(channels, keys, 87, ((), ()), width=2, node_cap=3)
        self.assertFalse(result['complete']); self.assertEqual(result['depth'], 1)
        self.assertIsNone(result['listed_log_mean']); self.assertEqual(result['pairs'], [])

    def test_difference_search_and_conditional_lists_preserve_mass_and_all_pairs(self):
        code, keys, channels = instance(4, 16)
        constraints = (((9, 1),), ((3, 0),))
        root = root_cell(keys, 4, constraints); pairs, logs = exhaustive(code, channels, root)
        expected = dict(zip(pairs, logs)); exact = logsumexp(logs) - math.log(len(pairs))
        for width in (2, 256):
            result = search(channels, keys, 4, constraints, width=width, mode='difference')
            self.assertEqual(result['reason'], 'difference_resolved'); self.assertFalse(result['complete'])
            final = conditional_readout(code, channels, constraints, result, width=256)
            self.assertLessEqual(final['log_mean_lower'], exact + 1e-12)
            self.assertGreaterEqual(final['log_mean_upper'], exact - 1e-12)
            for pair, value in zip(final['pairs'], final['log_weights']):
                self.assertAlmostEqual(value, expected[tuple(pair)], places=12)
            if width == 256:
                self.assertEqual(set(map(tuple, final['pairs'])), set(expected))
                self.assertAlmostEqual(final['listed_log_mean'], exact, places=12)

    def test_symbol_information_limits_and_low_snr_orders(self):
        probability = np.full(4, .25)
        np.testing.assert_allclose(symbol_information(0., probability), (0., 0.), atol=1e-12)
        np.testing.assert_allclose(symbol_information(100., probability), (1.5, 1.), atol=1e-10)
        joint, xor = symbol_information(1e-4, probability)
        self.assertAlmostEqual(joint * math.log(2) / 1e-4, 1., delta=3e-4)
        self.assertAlmostEqual(xor * math.log(2) / 1e-8, 1., delta=1e-3)


if __name__ == '__main__':
    unittest.main()
