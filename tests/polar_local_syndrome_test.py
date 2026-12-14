"""Exhaustive image, suffix-DP and candidate-order tests for locally constrained enumeration."""

from itertools import product
import unittest

import numpy as np

from baselines.polar import PolarCode
from framework.polar_local_syndrome import LocalSyndromeCode, ordered_errors, selected_image, suffix_costs, syndrome
from framework.polar_projected_code import integer


def words(bits):
    return np.array(list(product((0, 1), repeat=bits)), dtype=np.uint8)


class LocalSyndromeTest(unittest.TestCase):
    def test_selected_raw_image_equals_exact_syndrome_kernel(self):
        code = PolarCode(3, 8, 4)
        keys = [integer(row) for row in code.encode(np.eye(3, dtype=np.uint8)).T]
        for checks in (0, 2, 3):
            selected, columns, inverse = selected_image(keys, np.arange(8)[::-1], 3, checks)
            source = words(3)
            image = code.encode(source)[:, selected]
            kernel = [row for row in words(len(selected)) if syndrome(columns, row) == 0]
            self.assertEqual(set(map(integer, image)), set(map(integer, kernel)))
            np.testing.assert_array_equal(image[:, :3] @ inverse % 2, source)
            self.assertEqual(len(kernel), 8)

    def test_every_suffix_state_against_enumeration(self):
        columns = np.array([3, 5, 2, 1, 2, 4], dtype=np.uint32)
        weights = np.array([.3, .8, 1.2, 2.1, 1.7, .1])
        dynamic = suffix_costs(weights, columns, 3)
        for depth in range(7):
            expected = np.full(8, np.inf)
            for suffix in words(6 - depth):
                state = syndrome(columns[depth:], suffix)
                expected[state] = min(expected[state], float(suffix @ weights[depth:]))
            np.testing.assert_allclose(dynamic[depth], expected, rtol=0, atol=1e-14)

    def test_exhaustive_original_code_and_final_physical_order(self):
        rng = np.random.default_rng(61267)
        for checks in (0, 3, 5):
            decoder = LocalSyndromeCode(PolarCode(6, 32, 8), extra_checks=checks, list_size=64)
            llr = rng.normal(size=32)
            candidates, meta = decoder.query(llr)
            source = words(6)
            full_costs = (decoder.code.encode(source) ^ (llr < 0)) @ abs(llr)
            np.testing.assert_array_equal(candidates, source[np.argsort(full_costs, kind="stable")])
            selected = np.array(meta["selected_coordinates"])
            local_costs = (decoder.code.encode(candidates)[:, selected] ^ (llr[selected] < 0)) @ abs(llr[selected])
            np.testing.assert_allclose(meta["local_weights"], local_costs, rtol=0, atol=3e-15)
            self.assertTrue(meta["enumeration"]["complete_requested_list"])
            self.assertEqual(meta["enumeration"]["candidates"], 64)

    def test_first_bounded_list_is_locally_cheapest(self):
        llr = np.random.default_rng(88960).normal(size=32)
        for checks in (0, 4):
            decoder = LocalSyndromeCode(PolarCode(6, 32, 8), extra_checks=checks, list_size=7)
            candidates, meta = decoder.query(llr)
            source = words(6)
            selected = np.array(meta["selected_coordinates"])
            costs = (decoder.code.encode(source)[:, selected] ^ (llr[selected] < 0)) @ abs(llr[selected])
            expected = source[np.argsort(costs, kind="stable")[:7]]
            self.assertEqual(set(map(integer, candidates)), set(map(integer, expected)))
            local_order = np.array(meta["local_order_payload_indices"])
            values = np.array(meta["local_weights"])[local_order]
            np.testing.assert_allclose(values, np.sort(costs)[:7], rtol=0, atol=3e-15)
            self.assertLessEqual(max(values), meta["enumeration"]["frontier_lower_bound"] + 3e-15)

    def test_observer_invariance_and_full_code_legality(self):
        decoder = LocalSyndromeCode(PolarCode(6, 32, 8), extra_checks=4, list_size=7)
        llr = np.random.default_rng(27643).normal(size=32)
        reference, reference_meta = decoder.query(llr)
        for truth in words(6)[::7]:
            candidates, meta = decoder.query(llr, truth=truth)
            np.testing.assert_array_equal(candidates, reference)
            self.assertEqual(meta["local_weights"], reference_meta["local_weights"])
            self.assertEqual(meta["enumeration"], reference_meta["enumeration"])
            self.assertEqual(meta["truth_in_candidates"], integer(truth) in set(map(integer, reference)))
            selected = meta["selected_coordinates"]
            expected = (decoder.code.encode(truth)[selected] ^ (llr[selected] < 0)) @ abs(llr[selected])
            self.assertAlmostEqual(meta["truth_local_weight"], expected, places=13)

    def test_caps_keep_explicit_incomplete_frontier(self):
        code = PolarCode(3, 8, 4)
        llr = np.linspace(-1, 1, 8)
        for options, reason in ((dict(max_nodes=1), "node_cap"), (dict(max_heap=1), "heap_cap")):
            decoder = LocalSyndromeCode(code, extra_checks=0, list_size=8, **options)
            candidates, meta = decoder.query(llr)
            self.assertEqual(candidates.shape, (0, 3))
            self.assertEqual(meta["enumeration"]["termination"], reason)
            self.assertFalse(meta["enumeration"]["complete_requested_list"])
            self.assertIsNotNone(meta["enumeration"]["frontier_lower_bound"])
            self.assertEqual(meta["enumeration"]["suffix_minimum"], meta["enumeration"]["frontier_lower_bound"])

    def test_ties_and_zero_channel_do_not_explode_breadth_first(self):
        decoder = LocalSyndromeCode(PolarCode(6, 32, 8), extra_checks=4, list_size=7, max_nodes=200)
        candidates, meta = decoder.query(np.zeros(32), truth=np.zeros(6, dtype=np.uint8))
        self.assertEqual(len(candidates), 7)
        self.assertEqual(len(set(map(integer, candidates))), 7)
        self.assertTrue(meta["truth_in_candidates"])
        self.assertTrue(meta["enumeration"]["complete_requested_list"])
        self.assertLess(meta["enumeration"]["nodes_popped"], 200)
        self.assertTrue(all(value == 0 for value in meta["full_weights"]))

    def test_noiseless_valid_word_and_repeated_waveform_scale(self):
        code = PolarCode(6, 32, 8)
        decoder = LocalSyndromeCode(code, extra_checks=4, list_size=7)
        for truth in (np.zeros(6, dtype=np.uint8), np.array([1, 0, 0, 1, 1, 0], dtype=np.uint8)):
            signs = 1.0 - 2.0 * code.encode(truth)
            for multiplicity in (1, 2, 3):
                candidates, meta = decoder.query(10 * multiplicity * signs, truth=truth)
                np.testing.assert_array_equal(candidates[0], truth)
                self.assertTrue(meta["truth_in_candidates"])
                self.assertEqual(meta["truth_full_weight"], 0)

    def test_large_structure_and_declared_memory_without_channel_run(self):
        decoder = LocalSyndromeCode(PolarCode(87, 512, 16))
        self.assertEqual(decoder.metadata["local_length"], 103)
        self.assertEqual(decoder.metadata["syndrome_states"], 65536)
        self.assertEqual(decoder.metadata["dp_array_bytes"], 104 * 65536 * 8)
        self.assertEqual(decoder.metadata["list_size"], 4096)
        self.assertEqual(decoder.metadata["max_nodes"], 2_000_000)

    def test_invalid_configuration_refuses_instead_of_fallback(self):
        code = PolarCode(3, 8, 4)
        for options in (dict(extra_checks=6), dict(extra_checks=-1), dict(list_size=0), dict(max_heap=0)):
            with self.assertRaises(ValueError):
                LocalSyndromeCode(code, **options)
        with self.assertRaises(ValueError):
            selected_image([0] * 8, np.ones(8), 3, 0)

    def test_constant_output_cannot_consume_local_check_budget(self):
        keys = [1, 2, 3, 0]
        selected, columns, inverse = selected_image(keys, np.array([3., 2., 1., 100.]), 2, 1)
        self.assertEqual(selected.tolist(), [0, 1, 2])
        self.assertEqual(columns.tolist(), [1, 1, 1])
        np.testing.assert_array_equal(inverse, np.eye(2, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "nonconstant"):
            selected_image(keys, np.ones(4), 2, 2)


if __name__ == "__main__":
    unittest.main()
