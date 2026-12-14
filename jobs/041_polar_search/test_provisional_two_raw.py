"""Check both raw queries, the count refit and final readout against preserved complete receiver paths."""

from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import numpy as np

import provisional_allocate as reference
from baselines.odma_polar import ODMAPolarBaseline
from framework import polar_two_raw
from framework.polar_tractable import PolarModel, PolarScenario
from provisional_trial import geometry, input_snapshot, make_frame, measure


class TwoRawTest(unittest.TestCase):
    def test_complete_entry_and_fixed_deficits(self):
        block = ODMAPolarBaseline(15, 512, 40219, prefix_bits=5, code_length=32, crc_bits=16, list_size=128)
        m = PolarModel(block.polar, block.positions, np.full(block.positions.shape, np.sqrt(1/32)), block.n)
        anchor, missing = (1 << m.b) + 7, (7 << m.b) + 11
        for copies in (1, 2):
            truth = {anchor: 1, missing: copies}
            sc = PolarScenario(m, m.waveform(anchor) + copies*m.waveform(missing), copies+1, .002)
            counts, meta = polar_two_raw.run(sc)
            expected, _ = reference.run(sc, rule="raw")
            self.assertEqual(counts, expected)
            pre = dict(complete=True, bank=[anchor], cancellation_action=[(anchor,1)])
            out, trace = polar_two_raw.finish(sc, {anchor:1}, pre)
            ctx = reference.prefix(sc, pre)
            same, arm = reference.second(sc, ctx, "raw")
            self.assertEqual(out, same)
            self.assertEqual(out, truth)
            self.assertEqual(trace["bank"], arm["bank"])
            for q, base in zip(trace["terminal_queries"], [ctx["first"], arm["query"]]):
                self.assertEqual(q["pattern"], base["pattern"])
                self.assertEqual(q["ids"], base["ids"])
                self.assertEqual(q["list_metrics"], base["metrics"])
                self.assertEqual(q["llr_sha256"], base["llr_sha256"])


def read(p):
    return json.loads(p.read_bytes())


def audit(root, panel):
    source = root / "allocation_fresh" / panel
    if not (source / "summary.json").exists():
        raise ValueError("Await the audited cohort summary")
    shared = root / "rate_fresh" / panel
    chosen = {}
    for file in sorted(source.glob("frame_*.json")):
        row = read(file)
        receipt = read(shared / "prefix_receipts" / file.name)
        if "first" in row:
            changed = dict(row["intermediate"]) != dict(receipt["meta"]["cancellation_action"])
            condition = "changed" if changed else "unchanged"
        else:
            condition = "inactive"
        chosen.setdefault(condition, (row,receipt))
    checked = {}
    for condition, (row,receipt) in chosen.items():
        model, _ = geometry(row["seed"])
        sc, labels = make_frame(model, row["seed"], 0)
        assert Counter(labels) == Counter(dict(row["truth"])) and input_snapshot(sc) == row["input"]
        if condition == "changed":
            counts, meta = polar_two_raw.run(sc)
        else:
            counts, meta = polar_two_raw.finish(sc, dict(receipt["action"]), receipt["meta"])
        arm = row["arms"]["raw"]
        assert counts == dict(arm["action"])
        queries = meta["terminal_queries"]
        assert len(queries) == arm["calls"]
        bank = set(receipt["meta"]["bank"])
        if queries:
            assert dict(queries[0]["fit"]) == dict(row["intermediate"])
            for q, saved in zip(queries, [row["first"], row["second"]["raw"]]):
                assert all(q[k] == saved[k] for k in ("ids", "pattern", "llr_sha256"))
                assert q["list_metrics"] == saved["metrics"]
                bank.update(saved["ids"])
            if condition == "unchanged":
                assert queries[0]["pattern"] != queries[1]["pattern"]
        assert set(meta["bank"]) == bank
        score = measure(counts, bank, Counter(labels))
        assert all(score[k] == arm[k] for k in ("misses", "false", "matched", "floor"))
        checked[condition] = dict(seed=row["seed"], misses=score["misses"], calls=len(queries))
    return checked


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] in ("confirmation", "replication"):
        print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), indent=2))
    else:
        unittest.main()
