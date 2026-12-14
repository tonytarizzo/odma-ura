"""Exact-byte query reuse and terminal count-loss monotonicity, including repeated messages."""

from collections import Counter
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import continue_cavity, run as old_run
from framework.polar_count_feedback import PayloadMemo, continue_feedback, run, support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import PolarModel, PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


class CountFeedbackTest(unittest.TestCase):
    def test_exact_bytes_nearby_inputs_pattern_reconstruction_and_copy_isolation(self):
        code = PolarCode(3, 16, 4, 128)
        decoder = PayloadMemo(code)
        llr = np.linspace(-1., 1., 16)
        original, original_metrics = code.decode_list(llr)
        first, metrics = decoder.decode_list(llr)
        np.testing.assert_array_equal(first, original)
        np.testing.assert_array_equal(metrics, original_metrics)
        again, _ = decoder.decode_list(llr.copy())
        self.assertTrue(decoder.last_hit)
        different = llr.copy(); different[0] = np.nextafter(different[0], np.inf)
        decoder.decode_list(different)
        self.assertFalse(decoder.last_hit)
        self.assertEqual((decoder.calls, decoder.hits), (2, 1))
        decoder.decode_list(llr * 1.001)
        self.assertFalse(decoder.last_hit)
        model = PolarModel(code, np.arange(32).reshape(2, 16), np.full((2, 16), .25), 32)
        self.assertTrue(len(first))
        self.assertNotEqual([model.word(0, p) for p in first], [model.word(1, p) for p in again])
        first[:] ^= 1
        again[:] ^= 1
        replay, _ = decoder.decode_list(llr)
        np.testing.assert_array_equal(replay, original)
        stats = decoder.stats()
        self.assertEqual(stats["cache_entries"], 3)
        self.assertGreaterEqual(stats["cache_data_bytes"], 3 * llr.nbytes)
        self.assertEqual(stats["cache_bytes"], stats["cache_data_bytes"] + stats["cache_object_bytes"])
        with self.assertRaises(ValueError):
            decoder.decode_list(llr.reshape(2, 8))

    def test_empty_crc_list_is_cached_without_changing_shape_or_order(self):
        code = PolarCode(3, 16, 4, 1)
        invalid_crc_input = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)
        signs = 1 - 2 * PolarCode(7, 16, 0, 1).encode(invalid_crc_input).astype(float)
        decoder = PayloadMemo(code)
        first, metrics = decoder.decode_list(20 * signs)
        self.assertEqual(first.shape, (0, 3))
        self.assertEqual(metrics.shape, (0,))
        again, again_metrics = decoder.decode_list(20 * signs)
        self.assertEqual(again.shape, first.shape)
        self.assertEqual(again_metrics.shape, metrics.shape)
        self.assertEqual((decoder.calls, decoder.hits), (1, 1))

    def test_original_and_new_logical_trajectories_match_with_and_without_cache(self):
        scenario, truth = smoke_scenario()
        old_action, old_meta = old_run(scenario, mode="raw128")
        initial, ids = Counter(dict(old_meta["rollback_action"])), set(old_meta["base_bank"])
        old = old_meta["continuation"]
        query_keys = ("query", "sweep", "stage", "pattern", "list_size", "context", "restored", "restored_count",
                      "outside_count", "pending", "variance", "pre_action_sha256", "llr_sha256", "ids", "new_ids", "refit_index")
        for enabled in (False, True):
            action, bank, meta = continue_feedback(scenario, initial, ids, memoize=enabled)
            self.assertEqual(action, Counter(old_action))
            self.assertEqual(action, truth)
            self.assertEqual(bank, set(old_meta["bank"]))
            self.assertEqual(meta["sweeps"], old["sweeps"])
            for key in ("stop", "complete", "initial_refit_action", "sweep_cap_with_new_ids"):
                self.assertEqual(meta[key], old[key])
            self.assertEqual([{k: q[k] for k in query_keys} for q in meta["queries"]],
                             [{k: q[k] for k in query_keys} for q in old["queries"]])
            self.assertEqual([row["meta"]["moves"] for row in meta["refits"]], [row["meta"]["moves"] for row in old["refits"]])
            self.assertEqual(meta["actual_scl_calls"] + meta["cache_hits"], len(meta["queries"]))
            self.assertEqual(sum(q["cache_hit"] for q in meta["queries"]), meta["cache_hits"])
            self.assertGreaterEqual(meta["other_seconds"], 0)
            if not enabled:
                self.assertEqual(meta["cache_hits"], 0)
                self.assertEqual(meta["cache_entries"], 0)

    def test_terminal_addition_loss_is_pointwise_monotone_with_repeated_truth(self):
        model = PolarModel(PolarCode(1, 2, 0), np.arange(8).reshape(4, 2), np.full((4, 2), 1 / np.sqrt(2)), 8)
        scenario = PolarScenario(model, np.linspace(-.8, .9, 8), 3, .2)
        for values in product(range(4), repeat=3):
            action = Counter({word: count for word, count in enumerate(values) if count})
            if action.total() > 3:
                continue
            original = action.copy()
            completed, _ = support_completion(scenario, action, {0, 1, 2, 3})
            self.assertEqual(action, original)
            self.assertLessEqual(completed.total(), 3)
            self.assertTrue(all(completed[word] >= count for word, count in action.items()))
            for truth_words in product(range(4), repeat=3):
                truth = Counter(truth_words)
                self.assertGreaterEqual((truth & completed).total(), (truth & action).total())

    def test_capacity_all_fit_shortcut_multiplicities_and_exact_negative_gain_ranking(self):
        model = PolarModel(PolarCode(1, 2, 0), np.arange(8).reshape(4, 2), np.full((4, 2), 1 / np.sqrt(2)), 8)
        scenario = PolarScenario(model, np.zeros(8), 3, .2)
        action, ids = Counter({0: 2}), {0, 2}
        with patch("framework.polar_count_feedback.CountBank", side_effect=AssertionError("Unnecessary scoring")):
            completed, meta = support_completion(scenario, action, ids)
        self.assertEqual(completed, Counter({0: 2, 2: 1}))
        self.assertEqual(meta["method"], "all_fit")
        self.assertEqual(action, Counter({0: 2}))
        self.assertEqual(ids, {0, 2})
        before = Counter({0: 1, 1: 1})
        pool = {0, 1, 2, 4}
        bank = CountBank(scenario, pool)
        vector = bank.vector(before)
        expected = []
        for word in (2, 4):
            proposal = vector.copy(); proposal[bank.index[word]] += 1
            expected.append((bank.objective(proposal) - bank.objective(vector), word))
        best_gain = max(gain for gain, _ in expected)
        best_word = min(word for gain, word in expected if gain == best_gain)
        completed, meta = support_completion(scenario, before, pool)
        self.assertLess(best_gain, 0)
        self.assertEqual(meta["additions"], [(best_word, 1)])
        self.assertAlmostEqual(meta["steps"][0]["gain"], best_gain, places=12)
        self.assertEqual(completed.total(), 3)
        stopped, _ = support_completion(scenario, Counter({0: 3}), pool)
        self.assertEqual(stopped, Counter({0: 3}))

    def test_each_capacity_limited_addition_matches_exhaustive_objective_differences(self):
        model = PolarModel(PolarCode(1, 2, 0), np.arange(8).reshape(4, 2), np.full((4, 2), 1 / np.sqrt(2)), 8)
        scenario = PolarScenario(model, np.linspace(-.7, .9, 8), 3, .17)
        initial, pool = Counter({0: 1}), {0, 1, 2, 4, 6}
        completed, meta = support_completion(scenario, initial, pool)
        bank = CountBank(scenario, pool)
        current, available = initial.copy(), pool - set(initial)
        for step in meta["steps"]:
            before = bank.objective(bank.vector(current))
            gains = {}
            for word in available:
                proposed = current.copy(); proposed[word] += 1
                gains[word] = bank.objective(bank.vector(proposed)) - before
            chosen = min(available, key=lambda word: (-gains[word], word))
            self.assertEqual(step["word"], chosen)
            self.assertAlmostEqual(step["gain"], gains[chosen], places=12)
            current[chosen] += 1
            available.remove(chosen)
        self.assertEqual(current, completed)
        self.assertEqual(completed.total(), 3)

    def test_complete_wrapper_preserves_reference_contexts_and_repeated_counts(self):
        scenario, truth = smoke_scenario()
        old_action, old_meta = old_run(scenario, mode="raw128")
        for complete_support in (False, True):
            action, meta = run(scenario, memoize=True, complete_support=complete_support)
            self.assertEqual(Counter(action), truth)
            self.assertEqual(action, old_action)
            self.assertEqual(meta["rollback_action"], old_meta["rollback_action"])
            self.assertEqual(meta["base_bank"], old_meta["base_bank"])
            self.assertEqual(meta["bank"], old_meta["bank"])
            self.assertEqual(Counter(dict(meta["cancellation_action"])), truth)
            keys = ("sweep", "pattern", "pre_action_sha256", "llr_sha256", "ids", "new_ids", "refit_index")
            self.assertEqual([{k: q[k] for k in keys} for q in meta["continuation"]["queries"]],
                             [{k: q[k] for k in keys} for q in old_meta["continuation"]["queries"]])
            charged = meta["native"]["seconds"] + meta["rollback_seconds"] + meta["continuation"]["seconds"]
            if complete_support:
                self.assertEqual(meta["support_completion"]["additions"], [])
                charged += meta["support_completion"]["seconds"]
            else:
                self.assertIsNone(meta["support_completion"])
            self.assertGreaterEqual(meta["total_seconds"], charged)
            self.assertTrue(meta["complete"])


if __name__ == "__main__":
    unittest.main()
