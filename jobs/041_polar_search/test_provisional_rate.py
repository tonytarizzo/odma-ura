"""Unit tests plus optional cold readback against either preserved complete-receiver cohort."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import provisional_rate as reference
from baselines.odma_polar import ODMAPolarBaseline
from framework import polar_rate_challenge as public
from framework.polar_full_pattern import CountBank
from provisional_trial import finish, geometry, input_snapshot, make_frame, measure
from framework.polar_tractable import PolarModel, PolarScenario


class RateChallengeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        block = ODMAPolarBaseline(15, 512, 40219, prefix_bits=5, code_length=32, crc_bits=16, list_size=128)
        cls.model = PolarModel(block.polar, block.positions, np.full(block.positions.shape, np.sqrt(1/32)), block.n)

    def compare(self, sc):
        counts, meta = public.run(sc)
        expected, ref = reference.run(sc)
        q, baseline = meta["rate_challenge"], ref["challenge"]
        self.assertEqual(counts, expected)
        self.assertEqual(meta["bank"], baseline["bank"])
        for key in ("G", "selected", "issued"):
            self.assertEqual(q.get(key), baseline.get(key))
        if q["issued"]:
            for key in ("ids", "list_metrics", "pattern"):
                self.assertEqual(q[key], baseline[key])
            self.assertEqual(meta["cancellation_action"], baseline["fit"])
        return counts, q

    def test_fixed_saturated_and_repeated_counts(self):
        model = self.model
        wrong, actual = (1 << model.b) + 7, (1 << model.b) + 11
        for word, copies in ((wrong,1), (actual,1), (wrong,2), (actual,2)):
            truth = {actual: 1, word: copies-1} if word != actual else {actual: copies}
            truth = {w:c for w,c in truth.items() if c}
            sc = PolarScenario(model, sum(model.waveform(w)*c for w,c in truth.items()), copies, .002)
            pre = {word: copies}
            info = dict(complete=True, bank=[word], cancellation_action=list(pre.items()))
            def terminal(scenario, selector):
                return reference.finish(scenario, pre, info, selector)
            with patch.object(public, "terminal", terminal), patch.object(reference, "count_growth", return_value=(pre, info)):
                counts, q = self.compare(sc)
            self.assertEqual(counts, truth)
            self.assertEqual(q["issued"], word == wrong)

    def test_normal_complete_entry(self):
        model = self.model
        for variance in (.005, .2):
            rng = np.random.default_rng(2973)
            truth = [model.uniform(rng) for _ in range(3)]
            y = sum(model.waveform(w) for w in truth) + rng.normal(0, np.sqrt(variance), model.n)
            self.compare(PolarScenario(model, y, 3, variance))


def audit(root, panel):
    source = root / "rate_fresh" / panel
    if not (source / "summary.json").exists():
        raise ValueError("Await the audited cohort summary")
    examples = {}
    for p in sorted(source.glob("frame_*.json")):
        row = json.loads(p.read_bytes())
        q = row["gated"]["trace"]
        condition = "saturated_paid" if q["issued"] and not row["h"] else "paid" if q["issued"] else "unpaid"
        examples.setdefault(condition, row)
    checks = {}
    for condition, row in examples.items():
        seed = row["seed"]
        model, _ = geometry(seed)
        sc, labels = make_frame(model, seed, 0)
        assert labels == row["truth"] and input_snapshot(sc) == row["input"]
        counts, meta = public.run(sc)
        expected = row["gated"]
        q, target = meta["rate_challenge"], expected["trace"]
        assert all(q.get(k) == target.get(k) for k in ("G", "selected", "issued", "ids", "pattern", "list_metrics"))
        assert meta["bank"] == target["bank"] and counts == dict(expected["action"])
        if q["issued"]:
            assert dict(meta["cancellation_action"]) == dict(target["fit"])
            before = json.loads((source / "prefix_receipts" / f"frame_{seed}.json").read_bytes())
            _, after = finish(sc, dict(before["action"]), before["meta"], "magnitude")
            bank = CountBank(sc, after["bank"])
            fitted = Counter(dict(after["cancellation_action"]))
            r = sc.y - bank.matrix @ bank.vector(fitted)
            idx, phi = bank.atoms[q["selected"]]
            unit = 2 * model.amplitudes[q["pattern"]] * (r[idx] + phi)
            llr = unit / (sc.noise_var + (sc.k - fitted.total()) / model.n)
            assert q["llr_sha256"] == hashlib.sha256(llr.tobytes()).hexdigest()
        observed = measure(counts, meta["bank"], Counter(labels))
        assert all(observed[k] == expected[k] for k in ("misses", "false", "floor", "matched"))
        checks[condition] = dict(seed=seed, misses=observed["misses"], issued=q["issued"], llr_sha256=q.get("llr_sha256"))
    return checks


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] in ("confirmation", "replication"):
        print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), indent=2))
    else:
        unittest.main()
