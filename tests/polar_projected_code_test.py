"""Exact finite checks for derivative likelihoods, global compatibility and bounded beam accounting."""

from itertools import product
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_projected_code import BinaryBasis, ProjectedCode, boxplus, integer, top_indices


def payloads(b):
    return np.array(list(product((0, 1), repeat=b)), dtype=np.uint8)


def direct_scores(projector, llr, words):
    codewords = projector.code.encode(words)
    result = np.zeros(len(words))
    for leaf in projector.leaves:
        parity = np.bitwise_xor.reduce(codewords[:, leaf.cosets], axis=2)
        result += (1.0 - 2.0 * parity) @ boxplus(llr[leaf.cosets]) / 2
    return result


class ProjectedCodeTest(unittest.TestCase):
    def test_binary_basis_coordinates(self):
        basis = BinaryBasis((0b1010, 0b0110, 0b1100, 0b0011))
        self.assertEqual(len(basis.rows), 3)
        for values in product((0, 1), repeat=3):
            row = 0
            for bit, vector in zip(values, basis.rows):
                if bit:
                    row ^= vector
            self.assertEqual(basis.express(row), integer(values))

    def test_boxplus_exact_channel_marginal_and_sign_symmetry(self):
        rng = np.random.default_rng(1802)
        for size in (2, 4, 8):
            signs = 1.0 - 2.0 * payloads(size)
            even = np.prod(signs, axis=1) > 0
            for llr in (np.zeros(size), rng.normal(size=size), np.linspace(-12, 14, size)):
                score = signs @ llr / 2
                expected = logsumexp(score[even]) - logsumexp(score[~even])
                self.assertAlmostEqual(float(boxplus(llr)), expected, places=12)
                flips = rng.integers(2, size=size)
                self.assertAlmostEqual(float(boxplus(llr * (1 - 2 * flips))),
                                       float(boxplus(llr)) * (-1) ** int(flips.sum()), places=12)
        self.assertTrue(np.isfinite(boxplus(np.array([1e4, -1e4, 1e4, 1e4]))))

    def test_actual_crc_code_leaf_tables(self):
        projector = ProjectedCode(PolarCode(6, 32, 8))
        words = payloads(6)
        codewords = projector.code.encode(words)
        llr = np.random.default_rng(2180).normal(size=32)
        for leaf in projector.leaves:
            table = leaf.table(llr)
            parity = np.bitwise_xor.reduce(codewords[:, leaf.cosets], axis=2)
            expected = (1.0 - 2.0 * parity) @ boxplus(llr[leaf.cosets]) / 2
            indices = [sum(((row & integer(word)).bit_count() % 2) << j for j, row in enumerate(leaf.basis.rows))
                       for word in words]
            np.testing.assert_allclose(table[indices], expected, rtol=0, atol=4e-15)
            self.assertEqual(len(set(indices)), 1 << leaf.rank)

    def test_wide_beam_equals_exhaustive_surrogate_and_physical_rerank(self):
        projector = ProjectedCode(PolarCode(6, 32, 8), beam_size=64)
        llr = np.random.default_rng(3178).normal(size=32)
        candidates, meta = projector.query(llr)
        words = payloads(6)
        self.assertEqual({integer(word) for word in candidates}, set(range(64)))
        np.testing.assert_allclose(meta["surrogate_scores"], direct_scores(projector, llr, candidates), rtol=0, atol=4e-15)
        physical = (1.0 - 2.0 * projector.code.encode(words)) @ llr / 2
        np.testing.assert_array_equal(candidates, words[np.argsort(-physical, kind="stable")])
        self.assertEqual(len(candidates), 64)

    def test_truth_observer_does_not_change_receiver(self):
        projector = ProjectedCode(PolarCode(6, 32, 8), beam_size=4)
        llr = np.random.default_rng(5028).normal(size=32)
        candidates, reference = projector.query(llr)
        for truth in payloads(6):
            observed, meta = projector.query(llr, truth=truth)
            np.testing.assert_array_equal(observed, candidates)
            self.assertEqual(meta["surrogate_scores"], reference["surrogate_scores"])
            self.assertAlmostEqual(meta["truth_surrogate"], direct_scores(projector, llr, truth[None, :])[0], places=13)
            self.assertEqual(meta["truth_in_candidates"], any(np.array_equal(word, truth) for word in candidates))
            self.assertEqual(meta["first_pruned"] is None, meta["truth_in_candidates"])
            self.assertEqual(len(meta["leaf_ranks"]), len(projector.leaves))

    def test_exact_separable_top_k_cartesian_optimization(self):
        rng = np.random.default_rng(6109)
        for old_count, new_count, width in ((4, 32, 4), (8, 64, 8), (3, 8, 3)):
            for discrete in (False, True):
                old, new = rng.normal(size=old_count), rng.normal(size=new_count)
                if discrete:
                    old, new = np.round(old), np.round(new)
                full = old[:, None] + new[None, :]
                expected = top_indices(full, width)
                offsets = top_indices(new, width)
                compressed = old[:, None] + new[offsets][None, :]
                selected = top_indices(compressed, width)
                actual = (selected // len(offsets)) * new_count + offsets[selected % len(offsets)]
                np.testing.assert_array_equal(actual, expected)

    def test_nonseparable_expansion_guard(self):
        projector = ProjectedCode(PolarCode(3, 8, 4), beam_size=4, max_expansion=4)
        self.assertFalse(projector.stages[1]["separable"])
        with self.assertRaisesRegex(RuntimeError, "Coupled projection expansion"):
            projector.query(np.arange(8, dtype=float) / 8)

    def test_zero_payload_repeated_queries_and_legal_reconstruction(self):
        projector = ProjectedCode(PolarCode(6, 32, 8), beam_size=64)
        zero = np.zeros(6, dtype=np.uint8)
        llr = np.full(32, 30.0)
        first, meta = projector.query(llr, truth=zero)
        second, _ = projector.query(llr)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[0], zero)
        self.assertTrue(meta["truth_in_candidates"])
        self.assertEqual(len({integer(word) for word in first}), 64)
        zeros, zero_meta = projector.query(np.zeros(32), truth=zero)
        self.assertEqual(set(map(integer, zeros)), set(range(64)))
        self.assertEqual(zero_meta["truth_surrogate"], 0)

    def test_large_structure_without_channel_outcomes(self):
        projector = ProjectedCode(PolarCode(87, 512, 16))
        self.assertEqual(len(projector.leaves), 23)
        self.assertEqual(len(projector.basis.rows), 87)
        self.assertEqual([projector.leaves[stage["leaves"][0]].axes for stage in projector.stages[:2]], [(8,), (7,)])
        self.assertEqual([(stage["start"], stage["stop"]) for stage in projector.stages[:2]], [(0, 11), (11, 28)])
        self.assertTrue(all(not set(leaf.axes).intersection((7, 8)) for leaf in projector.leaves if len(leaf.axes) == 2))
        self.assertEqual(projector.metadata["table_entries"], 270208)
        self.assertEqual(projector.metadata["fwht_additions"], 4245952)
        for j in range(87):
            source = np.zeros(87, dtype=np.uint8)
            source[j] = 1
            coordinates = np.array([(row & (1 << j)).bit_count() % 2 for row in projector.basis.rows], dtype=np.uint8)
            np.testing.assert_array_equal(coordinates @ projector.inverse % 2, source)


if __name__ == "__main__":
    unittest.main()
