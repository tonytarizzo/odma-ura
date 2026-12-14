"""Legacy provenance, repeated counts and current-state queries without a stage-zero refit."""

from collections import Counter
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, cavity_query
from framework.polar_legacy_continuation import continue_legacy, count_action, prepare
from framework.polar_tractable import PolarModel, PolarScenario


def fixture(counts, k):
    model = PolarModel(PolarCode(1, 2, 0), np.arange(64).reshape(32, 2), np.full((32, 2), 1 / np.sqrt(2)), 64)
    y = np.zeros(model.n)
    for word, count in counts.items():
        y += count * model.waveform(word)
    return PolarScenario(model, y, k, .02)


class LegacyContinuationTest(unittest.TestCase):
    def test_fresh_provenance_and_rediscovered_native_ids(self):
        scenario = fixture({0: 1, 2: 1, 4: 1}, 3)
        initial, ids, progressive = Counter({0: 1, 2: 1, 4: 1}), {0, 2, 4, 18, 20}, {18}
        for query_trusted in (False, True):
            calls, snapshots, prepared_ids, native_sets = 0, [], [], []

            def decoder(code, llr):
                nonlocal calls
                index = calls % 8
                calls += 1
                values = np.empty((0, 1), dtype=np.uint8) if index == 2 and not query_trusted else np.array([[0]], dtype=np.uint8)
                return values, np.zeros(len(values))

            def readout(s, prepared, native_ids, fresh):
                snapshots.append(set(fresh))
                prepared_ids.append(id(prepared))
                native_sets.append(set(native_ids))
                return count_action(s, prepared, native_ids, fresh)

            with patch.object(PolarCode, "decode_list", autospec=True, side_effect=decoder), \
                    patch("framework.polar_legacy_continuation.prepare", wraps=prepare) as prep, \
                    patch("framework.polar_legacy_continuation.count_action", side_effect=readout):
                action, seen, meta = continue_legacy(scenario, initial, ids, [0, 2, 4], {0, 2, 4}, progressive)
            self.assertEqual(prep.call_count, 1)
            self.assertEqual(meta["initial_fresh_ids"], [18])
            self.assertEqual(meta["initial_seen_bank"], [0, 2, 4, 18, 20])
            self.assertEqual(meta["initial_action"], sorted(initial.items()))
            self.assertEqual(snapshots[0], {0, 2, 6, 18} | ({4} if query_trusted else set()))
            self.assertTrue(all(20 not in values for values in snapshots))
            self.assertTrue(all((4 in values) == query_trusted for values in snapshots))
            self.assertEqual(len(set(prepared_ids)), 1)
            self.assertTrue(all(values == {0, 2, 4} for values in native_sets))
            self.assertEqual(meta["queries"][0]["refit_index"], None)
            self.assertEqual(meta["queries"][1]["refit_index"], None)
            self.assertEqual(meta["refits"][0]["query"], 3)
            self.assertEqual(action, initial)
            self.assertTrue(ids.issubset(seen))
        self.assertEqual(initial, Counter({0: 1, 2: 1, 4: 1}))
        self.assertEqual(progressive, {18})
        self.assertEqual(ids, {0, 2, 4, 18, 20})

    def test_real_query_recovers_repeated_copy_and_updates_subsequent_context(self):
        scenario = fixture({0: 2, 2: 1}, 3)
        initial = Counter({0: 1, 2: 1})
        action, bank, meta = continue_legacy(scenario, initial, {0, 2}, [0, 2], {0, 2}, set())
        self.assertEqual(action, Counter({0: 2, 2: 1}))
        self.assertEqual(meta["initial_action"], sorted(initial.items()))
        self.assertEqual(meta["queries"][0]["pre_action_sha256"], action_hash(initial))
        self.assertEqual(meta["queries"][1]["pre_action_sha256"], action_hash(action))
        self.assertEqual(Counter(dict(meta["refits"][0]["action"])), action)
        self.assertTrue({0, 1, 2}.issubset(bank))
        self.assertIn(0, meta["final_fresh_ids"])
        self.assertEqual(initial, Counter({0: 1, 2: 1}))
        self.assertEqual(meta["stop"], "full_sweep_no_new_ids")
        current = initial.copy()
        prep = prepare(scenario, [0, 2])
        for sweep in meta["sweeps"]:
            rows = [row for row in meta["queries"] if row["sweep"] == sweep["sweep"]]
            raw = scenario.y.copy()
            for word, count in current.items():
                raw -= count * scenario.model.waveform(word)
            ranking = np.argsort(-np.abs(raw[scenario.model.positions]).sum(1), kind="stable")[:8].tolist()
            self.assertEqual(ranking, sweep["ranked_patterns"])
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual(row["pre_action_sha256"], action_hash(current))
                raw = prep[0].copy()
                for word in sorted(set(current) | {0, 2}):
                    difference = current[word] - int(word in {0, 2})
                    raw -= difference * scenario.model.waveform(word)
                llr, context = cavity_query(scenario, current, raw, row["pattern"])
                self.assertEqual(row["llr_sha256"], hashlib.sha256(llr.tobytes()).hexdigest())
                self.assertEqual(row["variance"], context["variance"])
                payloads, _ = scenario.model.code.decode_list(llr)
                self.assertEqual(row["ids"], [scenario.model.word(row["pattern"], p) for p in payloads])
                if row["refit_index"] is not None:
                    current = Counter(dict(meta["refits"][row["refit_index"]]["action"]))
        self.assertEqual(current, action)
        self.assertTrue(meta["complete"])
        self.assertGreaterEqual(meta["other_seconds"], 0)

    def test_no_new_seen_ids_means_no_readout_or_stage_zero_refit(self):
        scenario = fixture({0: 2, 2: 1}, 3)
        initial = Counter({0: 1, 2: 1})
        with patch.object(PolarCode, "decode_list", return_value=(np.empty((0, 1), dtype=np.uint8), np.empty(0))), \
                patch("framework.polar_legacy_continuation.count_action", wraps=count_action) as readout:
            action, seen, meta = continue_legacy(scenario, initial, {0, 2, 6}, [0, 2], {0, 2}, {6})
        self.assertEqual(action, initial)
        self.assertEqual(seen, {0, 2, 6})
        self.assertEqual(readout.call_count, 0)
        self.assertEqual(len(meta["queries"]), 8)
        self.assertEqual(len(meta["sweeps"]), 1)
        self.assertEqual(meta["stop"], "full_sweep_no_new_ids")


if __name__ == "__main__":
    unittest.main()
