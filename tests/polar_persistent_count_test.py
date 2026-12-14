"""Finite constrained count algebra and chronological restart reconstruction, without population outcomes."""

from collections import Counter
from copy import deepcopy
import itertools
import math
import unittest
from unittest.mock import patch

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, run
from framework.polar_full_pattern import CountBank
from framework.polar_count_feedback import support_completion
from framework.polar_persistent_count import MODES, PinnedCountBank, branch, historical_candidates
from framework.polar_tractable import PolarModel, PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


def fixture():
    code = PolarCode(2, 4, 0)
    positions = np.array([[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [0, 2, 4, 6]])
    model = PolarModel(code, positions, np.full((4, 4), .5), 8)
    return PolarScenario(model, np.array([.7, -.1, .9, .3, -.5, .2, -.8, .4]), 3, .17)


class PersistentCountTest(unittest.TestCase):
    def test_every_small_constrained_neighbor_and_selected_gain(self):
        scenario, ids = fixture(), [0, 1, 4, 9]
        ordinary = CountBank(scenario, ids)
        domains = checked = 0
        for values in itertools.product(range(4), repeat=4):
            counts = np.array(values)
            if counts.sum() > scenario.k:
                continue
            for lower in itertools.product(*(range(c + 1) for c in values)):
                bank = PinnedCountBank(scenario, ids, {w: c for w, c in zip(ids, lower) if c})
                before = ordinary.objective(counts)
                self.assertEqual(bank.objective(counts), before)
                h = scenario.k - int(counts.sum())
                residual = scenario.y - bank.matrix @ counts - h * bank.mean
                best, work = bank.gains(counts, residual, {})
                expected = [(0., "none", -1, -1)]
                pairs = [(-1, j, "add") for j in range(4) if h]
                pairs += [(i, -1, "drop") for i in range(4) if counts[i] > lower[i]]
                pairs += [(i, j, "swap") for i in range(4) if counts[i] > lower[i] for j in range(4) if i != j]
                for old, new, kind in pairs:
                    proposed = counts.copy()
                    if old >= 0: proposed[old] -= 1
                    if new >= 0: proposed[new] += 1
                    self.assertTrue(np.all(proposed >= lower))
                    expected.append((ordinary.objective(proposed) - before, kind, old, new))
                    checked += 1
                self.assertAlmostEqual(best[0], max(row[0] for row in expected), places=11)
                if best[1] != "none":
                    actual = next(row for row in expected if row[1:] == best[1:])
                    self.assertAlmostEqual(best[0], actual[0], places=11)
                self.assertEqual(work["candidate_gain_evaluations"], len(pairs))
                domains += 1
        self.assertEqual((domains, checked), (165, 900))

    def test_pinned_factorials_are_full_counts_and_release_restores_free_fit(self):
        model = PolarModel(PolarCode(2, 4, 0), np.tile(np.arange(4), (4, 1)), np.full((4, 4), .5), 4)
        scenario = PolarScenario(model, np.zeros(4), 2, .2)
        bank = PinnedCountBank(scenario, [0, 4], {0: 1})
        self.assertAlmostEqual(bank.objective([2, 0]) - bank.objective([1, 1]), -math.log(2), places=13)
        self.assertEqual(bank.objective([0, 1]), -np.inf)
        with self.assertRaisesRegex(ValueError, "lower bound"):
            bank.refit(Counter({4: 1}))
        pinned, _ = bank.refit(Counter({0: 1}))
        self.assertGreaterEqual(pinned[0], 1)
        bank.release()
        actual, meta = bank.refit(pinned)
        expected, reference = CountBank(scenario, [0, 4]).refit(pinned)
        self.assertEqual(actual, expected)
        self.assertEqual(meta["moves"], reference["moves"])

    def test_zero_lower_bounds_exactly_preserve_unrestricted_updates(self):
        scenario, ids = fixture(), [0, 1, 4, 9]
        for initial in (Counter(), Counter({0: 2, 4: 1}), Counter({1: 1, 9: 1})):
            action, meta = PinnedCountBank(scenario, ids, {}).refit(initial)
            expected, reference = CountBank(scenario, ids).refit(initial)
            self.assertEqual(action, expected)
            self.assertEqual({k: v for k, v in meta.items() if k != "seconds"},
                             {k: v for k, v in reference.items() if k != "seconds"})

    def test_historical_banks_thresholds_and_deterministic_selection(self):
        scenario = fixture()
        initial, terminal = Counter({0: 2, 1: 1}), Counter({4: 1})
        after_initial = Counter({0: 1, 1: 1})
        after_first = Counter({4: 1})
        initial_fit = dict(bank_size=2, outside_count=1,
            moves=[dict(kind="drop", old=0, new=None, gain=.3, outside_count=1)])
        first_fit = dict(bank_size=3, outside_count=2,
            moves=[dict(kind="swap", old=0, new=4, gain=.1, outside_count=1),
                   dict(kind="drop", old=1, new=None, gain=.1, outside_count=2)])
        last_fit = dict(bank_size=4, outside_count=2, moves=[])
        meta = dict(mode="raw128", initial_refit=initial_fit, initial_refit_action=sorted(after_initial.items()),
            final_bank_size=4, queries=[
                dict(query=0, pattern=1, ids=[4], new_ids=[4], refit_index=0, pre_action_sha256=action_hash(after_initial)),
                dict(query=1, pattern=2, ids=[9], new_ids=[9], refit_index=1, pre_action_sha256=action_hash(after_first))],
            refits=[dict(query=0, new_ids=[4], meta=first_fit), dict(query=1, new_ids=[9], meta=last_fit)])
        rows = historical_candidates(scenario, initial, [0, 1], meta, terminal)
        self.assertEqual([(r["word"], r["threshold"], r["query"], r["move"]) for r in rows],
                         [(0, 1, 0, 0), (1, 1, 0, 1), (0, 2, -1, 0)])
        self.assertEqual(rows[0]["bank"], [0, 1, 4])
        self.assertEqual(Counter(dict(rows[0]["action"])), after_initial)
        self.assertEqual(rows[2]["bank"], [0, 1])
        self.assertNotIn(9, rows[0]["bank"])
        with self.assertRaisesRegex(ValueError, "future or incomplete"):
            historical_candidates(scenario, initial, [0, 1, 9], meta, terminal)
        corrupted = deepcopy(meta)
        corrupted["refits"][0]["meta"]["moves"][0]["new"] = 9
        with self.assertRaisesRegex(ValueError, "future or absent"):
            historical_candidates(scenario, initial, [0, 1], corrupted, terminal)
        with self.assertRaisesRegex(ValueError, "terminal cancellation"):
            historical_candidates(scenario, initial, [0, 1], meta, Counter({4: 2}))

    def test_actual_finite_receiver_history_reconstructs_without_future_ids(self):
        scenario, _ = smoke_scenario()
        terminal, meta = run(scenario, mode="raw128")
        rows = historical_candidates(scenario, Counter(dict(meta["rollback_action"])), meta["base_bank"],
                                     meta["continuation"], Counter(terminal))
        for row in rows:
            action = Counter(dict(row["action"]))
            self.assertEqual(action[row["word"]], row["threshold"])
            self.assertLess(terminal.get(row["word"], 0), row["threshold"])
            allowed = set(meta["base_bank"])
            for query in meta["continuation"]["queries"][:row["query"] + 1]:
                allowed.update(query["ids"])
            self.assertEqual(set(row["bank"]), allowed)

    def branch_fixture(self):
        original, _ = smoke_scenario()
        model = PolarModel(original.model.code, np.tile(original.model.positions, (2, 1)),
                           np.tile(original.model.amplitudes, (2, 1)), original.model.n)
        scenario = PolarScenario(model, np.zeros(model.n), 3, .2)
        initial = Counter({0: 1})
        terminal, fit = CountBank(scenario, [0]).refit(initial)
        self.assertFalse(terminal)
        event = dict(word=0, threshold=1, action=sorted(initial.items()), bank=[0], query=-1, refit=-1, move=0,
                     kind="drop", gain=fit["moves"][0]["gain"])
        return scenario, event, terminal

    def test_window_pin_persistence_release_without_new_ID_and_common_reconciliation(self):
        scenario, event, terminal = self.branch_fixture()
        outputs = {}
        for mode in MODES:
            counts, bank, meta = branch(scenario, event, terminal, [0], [], mode=mode)
            outputs[mode] = meta
            self.assertTrue(meta["complete"])
            self.assertEqual(len(meta["queries"]), 12 if mode == "terminal512" else 32)
            self.assertEqual(meta["ranked_patterns"], [q["pattern"] for q in meta["queries"]])
            self.assertEqual(meta["reconciliation_initial_action"], [])
            expected, _ = CountBank(scenario, bank).refit(terminal)
            expected, _ = support_completion(scenario, expected, bank)
            self.assertEqual(counts, expected)
            self.assertEqual(meta["actual_scl_calls"] + meta["cache_hits"], len(meta["queries"]))
            self.assertGreaterEqual(meta["other_seconds"], 0)
        self.assertTrue(all(q["lower"] == [(0, 1)] for q in outputs["persistent"]["queries"]))
        single = outputs["one_query"]
        self.assertEqual(single["queries"][0]["lower"], [(0, 1)])
        self.assertFalse(single["queries"][0]["new_ids"])
        self.assertEqual(single["refits"][0]["phase"], "release")
        self.assertEqual(single["refits"][0]["query"], 0)
        self.assertFalse(single["refits"][0]["lower"])
        self.assertTrue(all(not q["lower"] for q in single["queries"][1:]))
        self.assertEqual(outputs["persistent"]["queries"][0]["llr_sha256"], single["queries"][0]["llr_sha256"])

    def test_first_new_response_is_constrained_before_one_query_release(self):
        scenario, event, terminal = self.branch_fixture()
        def synthetic_list(code, llr):
            return np.ones((1, code.payload_bits), dtype=np.uint8), np.zeros(1)
        with patch.object(PolarCode, "decode_list", synthetic_list):
            _, _, persistent = branch(scenario, event, terminal, [0], [], mode="persistent")
            _, _, single = branch(scenario, event, terminal, [0], [], mode="one_query")
        self.assertTrue(single["queries"][0]["new_ids"])
        self.assertEqual(single["queries"][0]["refit_indices"], [0, 1])
        self.assertEqual([r["phase"] for r in single["refits"][:2]], ["new_ids", "release"])
        self.assertEqual(single["refits"][0]["lower"], [(0, 1)])
        self.assertEqual(single["refits"][0]["meta"]["moves"], persistent["refits"][0]["meta"]["moves"])
        self.assertFalse(single["refits"][1]["lower"])

    def test_terminal_allocation_skips_only_declared_primary_contexts(self):
        scenario, event, terminal = self.branch_fixture()
        current = action_hash(terminal)
        old = action_hash(Counter({0: 1}))
        contexts = [dict(list_size=128, pattern=0, pre_action_sha256=current),
                    dict(list_size=512, pattern=1, pre_action_sha256=current),
                    dict(list_size=128, pattern=2, pre_action_sha256=old)]
        _, _, raw = branch(scenario, event, terminal, [0], contexts, mode="terminal128")
        self.assertEqual(raw["allocation_skipped_patterns"], [0])
        self.assertEqual(raw["ranked_patterns"], list(range(1, 33)))
        self.assertFalse(raw["queries"][0]["primary_context_seen"])
        _, _, wide = branch(scenario, event, terminal, [0], contexts, mode="terminal512")
        self.assertEqual(wide["ranked_patterns"], list(range(12)))
        self.assertFalse(wide["allocation_skipped_patterns"])

    def test_shared_no_event_skip_and_invalid_terminal_counts(self):
        scenario, _, terminal = self.branch_fixture()
        expected, _ = support_completion(scenario, terminal, [0])
        for mode in MODES:
            counts, bank, meta = branch(scenario, None, terminal, [0], [], mode=mode)
            self.assertEqual(counts, expected)
            self.assertEqual(bank, {0})
            self.assertFalse(meta["queries"])
            self.assertFalse(meta["refits"])
            self.assertEqual(meta["stop"], "no_eligible_event")
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            branch(scenario, None, {0: 1.5}, [0], [], mode="persistent")


if __name__ == "__main__":
    unittest.main()
