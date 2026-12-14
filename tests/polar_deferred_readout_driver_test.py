"""Tiny chronological native capture, exact readout comparison and cost-gate checks."""

import copy
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

JOBS = Path(__file__).resolve().parents[1]/"jobs/037_polar_tractable"
sys.path.insert(0, str(JOBS))
import diagnose_deferred_readout as study
from diagnose_native_repetition import RecordedRepetition
from diagnose_native_rate_zero import input_snapshot, native_replay
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario, integer


class DeferredReadoutDriverTest(unittest.TestCase):
    def setUp(self):
        code = PolarCode(2, 8, 4, 3)
        positions = np.arange(32).reshape(4, 8)
        model = PolarModel(code, positions, np.ones((4, 8))/np.sqrt(8), 32)
        s = PolarScenario(model, model.waveform(5), 1, .001)
        accepted, meta, trace, _ = native_replay(s, RecordedRepetition)
        queries = [dict(query=i, llr_sha256=hashlib.sha256(llr).hexdigest(), payload_ids=[integer(p) for p in words],
                        metrics=metrics.tolist()) for i, (llr, words, metrics) in enumerate(trace)]
        native = dict(meta=meta, accepted=sorted(accepted.items()), queries=queries, matches_timed_aggregate=True)
        self.archive = dict(arms={"candidate": {"meta": {"native": copy.deepcopy(meta)}}}, input_snapshot=input_snapshot(s),
                            native_audit={"arms": {"candidate": native}, "checks": {"finite": True}})
        self.scenario = s

    def test_rebuild_actual_native_inputs_and_both_providers(self):
        contexts = study.capture(self.scenario, self.archive)
        self.assertEqual(len(contexts), len(self.archive["native_audit"]["arms"]["candidate"]["queries"]))
        self.assertTrue(all(not llr.flags.writeable for _, llr, _, _ in contexts))
        self.assertGreater(sum(len(words) for _, _, words, _ in contexts), 0)
        for provider in study.PROVIDERS.values():
            result = study.run_queries(self.scenario.model, contexts, provider)
            self.assertEqual(result["differences"], 0)
            self.assertGreater(result["seconds"], result["setup_seconds"])
            self.assertEqual(result["rows"][0]["full_ids"][0], 5)

    def test_archive_corruption_rejected(self):
        for target in ("llr", "snapshot", "timed", "accepted", "index"):
            with self.subTest(target=target):
                bad = copy.deepcopy(self.archive)
                native = bad["native_audit"]["arms"]["candidate"]
                if target == "llr":
                    native["queries"][0]["llr_sha256"] = "wrong"
                elif target == "snapshot":
                    bad["input_snapshot"]["arrays"]["y"] = "wrong"
                elif target == "timed":
                    bad["arms"]["candidate"]["meta"]["native"]["rounds"] = []
                elif target == "accepted":
                    native["accepted"] = []
                else:
                    native["queries"][0]["query"] += 1
                with self.assertRaises(ValueError):
                    study.capture(self.scenario, bad)

    def test_bytewise_metric_gate(self):
        contexts = study.capture(self.scenario, self.archive)
        pattern, llr, words, scores = contexts[0]
        altered = [(pattern, llr, words, np.nextafter(scores, np.inf)), *contexts[1:]]
        result = study.run_queries(self.scenario.model, altered, study.PROVIDERS["B"])
        self.assertEqual(result["differences"], 1)

    def test_summary_cost_concentration_and_completeness(self):
        rows = []
        for index, (seed, calls) in enumerate(zip(study.SEEDS, study.CALLS, strict=True)):
            blocks = []
            for turn in range(2):
                order = ["A", "B"] if (index+turn)%2 == 0 else ["B", "A"]
                arms = {name: dict(rows=[{"query": i, "archive_equal": True} for i in range(calls)], seconds=1. if name=="A" else .9,
                                   setup_seconds=.01, differences=0, verification_seconds=0.) for name in order}
                blocks.append(dict(order=order, arms=arms))
            rows.append(dict(seed=seed, calls=calls, rounds=blocks, capture_and_geometry_seconds=1., warmup={}))
        self.assertTrue(study.summary(rows)["passed"])
        for block in rows[0]["rounds"]:
            block["arms"]["B"]["seconds"] = 3.
        self.assertFalse(study.summary(rows)["passed"])
        with self.assertRaises(ValueError):
            study.summary(rows[:-1])
        rows[0]["rounds"][0]["arms"]["A"]["rows"].pop()
        with self.assertRaises(ValueError):
            study.summary(rows)


if __name__ == "__main__":
    unittest.main()
