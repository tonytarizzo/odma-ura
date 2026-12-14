"""Common-state branch separation, complete-bank physical reconciliation and doubled raw-query scheduling."""

from collections import Counter
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from baselines.polar import PolarCode
from framework.polar_complementary_cavity import continue_complementary, continue_raw210, run
from framework.polar_count_cavity import action_hash, cavity_query
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import PolarModel, PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


class ComplementaryTest(unittest.TestCase):
    def test_full_bank_union_uses_common_initial_action_and_preserves_multiplicities(self):
        model = PolarModel(PolarCode(2, 4, 0), np.arange(32).reshape(8, 4), np.full((8, 4), .5), 32)
        scenario = PolarScenario(model, 2 * model.waveform(0) + model.waveform(8), 3, .02)
        initial, ids = Counter({4: 3}), {4}
        starts, refit_starts = [], []

        def branch(s, action, bank, *, mode, progress):
            starts.append((mode, action.copy(), set(bank)))
            action.clear()
            bank.clear()
            result = ({0: 3}, {0, 4, 16}) if mode == "all_ids" else ({8: 3}, {4, 8, 20})
            return Counter(result[0]), result[1], {"complete": True}

        class RecordingBank(CountBank):
            def refit(self, action, max_moves=2000):
                refit_starts.append(Counter(action))
                return super().refit(action, max_moves=max_moves)

        with patch("framework.polar_complementary_cavity.continue_cavity", side_effect=branch), \
                patch("framework.polar_complementary_cavity.CountBank", RecordingBank):
            action, bank, meta = continue_complementary(scenario, initial, ids)
        self.assertEqual(starts, [("all_ids", initial, ids), ("raw128", initial, ids)])
        self.assertEqual(initial, Counter({4: 3}))
        self.assertEqual(ids, {4})
        self.assertEqual(refit_starts, [initial])
        self.assertEqual(bank, {0, 4, 8, 16, 20})
        self.assertEqual(action, Counter({0: 2, 8: 1}))
        self.assertTrue(meta["complete"])
        self.assertTrue(meta["merge"]["converged"])
        self.assertNotEqual(action, Counter(dict(meta["branches"]["all_ids"]["action"])))
        self.assertNotEqual(action, Counter(dict(meta["branches"]["raw128"]["action"])))

    def test_double_raw_budget_uses_latest_physical_action_and_stops_after_full_sweep(self):
        model = PolarModel(PolarCode(2, 4, 0), np.arange(128).reshape(32, 4), np.tile([.1, .7, .1, .7], (32, 1)), 128)
        scenario = PolarScenario(model, model.waveform(2), 1, .01)
        initial, ids = Counter({0: 1}), {0}
        action, bank, meta = continue_raw210(scenario, initial, ids)
        self.assertEqual(action, Counter({2: 1}))
        self.assertEqual(Counter(dict(meta["initial_refit_action"])), initial)
        self.assertEqual(meta["query_budget_per_sweep"], 12)
        self.assertEqual(meta["stop"], "full_sweep_no_new_ids")
        self.assertEqual(initial, Counter({0: 1}))
        self.assertEqual(ids, {0})
        first, second = meta["queries"][:2]
        self.assertEqual(first["pre_action_sha256"], action_hash(initial))
        llr, _ = cavity_query(scenario, initial, scenario.y - model.waveform(0), first["pattern"])
        self.assertEqual(first["llr_sha256"], hashlib.sha256(llr.tobytes()).hexdigest())
        self.assertEqual(second["pre_action_sha256"], action_hash(action))
        self.assertTrue(set(range(4)).issubset(bank))
        for sweep in meta["sweeps"]:
            rows = [row for row in meta["queries"] if row["sweep"] == sweep["sweep"]]
            self.assertEqual(len(rows), 12)
            self.assertEqual([row["pattern"] for row in rows], sweep["ranked_patterns"])
            self.assertTrue(all(row["context"] == "raw" and row["list_size"] == 128 for row in rows))
            self.assertTrue(sweep["complete_sweep"])

    def test_complete_wrapper_smoke_and_charged_independent_branches(self):
        scenario, truth = smoke_scenario()
        action, meta = run(scenario)
        self.assertEqual(Counter(action), truth)
        continuation = meta["continuation"]
        self.assertTrue(continuation["complete"])
        branch_seconds = sum(branch["wall_seconds"] for branch in continuation["branches"].values())
        self.assertGreaterEqual(continuation["seconds"], branch_seconds + continuation["merge"]["seconds"])
        initial = Counter(dict(meta["rollback_action"]))
        self.assertEqual(initial, truth)
        for branch in continuation["branches"].values():
            self.assertEqual(branch["initial_action_sha256"], action_hash(initial))
            self.assertEqual(Counter(dict(branch["meta"]["initial_refit_action"])), initial)
            self.assertGreaterEqual(branch["wall_seconds"], branch["meta"]["seconds"])
        expected_union = set(meta["base_bank"])
        for branch in continuation["branches"].values():
            expected_union.update(branch["bank"])
        self.assertEqual(set(meta["bank"]), expected_union)
        raw, raw_meta = run(scenario, mode="raw210")
        self.assertEqual(Counter(raw), truth)
        self.assertEqual(raw_meta["rollback_action"], meta["rollback_action"])
        self.assertEqual(raw_meta["base_bank"], meta["base_bank"])
        self.assertTrue(raw_meta["continuation"]["complete"])

    def test_incomplete_branch_cannot_be_hidden_by_successful_merge(self):
        model = PolarModel(PolarCode(2, 4, 0), np.arange(32).reshape(8, 4), np.full((8, 4), .5), 32)
        scenario = PolarScenario(model, model.waveform(0), 1, .02)

        def branch(s, action, ids, *, mode, progress):
            return Counter({0: 1}), {0, 4}, {"complete": mode != "all_ids"}

        with patch("framework.polar_complementary_cavity.continue_cavity", side_effect=branch):
            action, _, meta = continue_complementary(scenario, Counter({0: 1}), {0})
        self.assertEqual(action, Counter({0: 1}))
        self.assertTrue(meta["merge"]["converged"])
        self.assertFalse(meta["complete"])


if __name__ == "__main__":
    unittest.main()
