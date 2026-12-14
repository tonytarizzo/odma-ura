"""Run the operating-point, receiver and scheduler checks without any real submission."""
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from curve_stats import COLUMNS, audit, best, compare, crossing, resample
from curves import DESIGNS, GRID, HIGH, JOB, LOW, LOWER_GRID, merge, release, worker
from paired import MAIN, load_at
from projection import independent
from structure import Derivative
import waveforms
import trials


class Inference(unittest.TestCase):
    def test_persistent_and_open(self):
        a, b = [.04, .01], [.06, .03]
        curves = [[a, a, a], [a, b, b], [a, b, a], [b, [.05+6e-17, .02], a], [[.07, .03], [.03, .0175], a]]
        d = crossing([220, 230, 240], curves)
        np.testing.assert_allclose(d, [[-np.inf, -np.inf, 2.20], [2.40, np.inf, np.inf], [2.30, 2.35, 2.40],
                                       [2.20, 2.30, 2.30], [2.20, 2.28, 2.30]])
        ci = compare(d[[2, 2]], d[[0, 0]])
        self.assertTrue(np.isnan(ci["point"]))
        np.testing.assert_allclose(ci["linear"], [.15, np.inf])
        np.testing.assert_allclose(ci["grid"], [.10, np.inf])

    def test_paired_fixed_controls(self):
        arms = {name: [x, x+10] for name, x in (("dec6", 260), ("dec12", 265), ("guard", 245))}
        seeds = range(12)
        table = {(s, name, x): [.075-.05*j+.001*s, .01, .05] for s in seeds for name, db in arms.items() for j,x in enumerate(db)}
        r = resample(seeds, table, arms, draws=500)
        delta = compare(best(r), r["guard"])
        np.testing.assert_allclose(delta["linear"], [.15, .15])
        np.testing.assert_allclose(delta["grid"], [.05, .25])
        self.assertEqual(sum(load_at(i)==250 for i in range(120)), 96)
        self.assertEqual(list(HIGH.values()).count(250), 256)
        self.assertEqual(list(LOW.values()).count(0), 64)

    def test_sign_exclusion(self):
        rng = np.random.default_rng(48023)
        llr = rng.standard_normal(256)*3
        for compressed in (True, False):
            model = Derivative(compressed)
            m, omitted, full = model.message(llr, evidence=True)
            for j in (0, 2, 56, 128, 131, 255):
                raw = llr.copy()
                raw[j] = 0
                mean, _, z = model.message(raw, evidence=True)
                np.testing.assert_allclose([mean[j], z], [m[j], omitted[j]], atol=1e-12)
                if j:
                    self.assertAlmostEqual(full, z+np.log1p(m[j]*np.tanh(.5*llr[j])))

    def test_binary_elimination(self):
        rng = np.random.default_rng(48156)
        rows = rng.integers(0, 1<<44, size=(30, 8, 2), dtype=np.uint64)
        rows[10:, 4] = rows[10:, 0] ^ rows[10:, 3]
        np.testing.assert_array_equal(independent(rows), np.arange(30) < 10)


class Campaign(unittest.TestCase):
    def test_worker_and_audit(self):
        with TemporaryDirectory() as tmp:
            arms = ["known", "guard"]
            codes = release(arms)[1]
            seed, dbs = 4800021, [240, 250]
            worker(Path(tmp), arms, codes, seed, 0, dbs)
            with patch("curves.evaluate", side_effect=AssertionError("unnecessary call")):
                worker(Path(tmp), arms, codes, seed, 0, dbs)
            table = merge(Path(tmp), arms, codes, {seed: 0}, dbs)
            self.assertEqual(len(table), 4)
            with self.assertRaises(ValueError):
                audit([], MAIN, {seed: 250})
            with self.assertRaises(ValueError):
                audit([dict(arm="known", db=250, seed=seed, k=0, action=[], final={})], {"known":[250]}, {seed: 0})

    def test_joint_design(self):
        self.assertTrue({250, 270} <= set(GRID) & set(LOWER_GRID))
        seed = 4800049
        arms = ["joint", *DESIGNS]
        codes = release(arms)[1]
        self.assertEqual(len(set(codes.values())), len(arms))
        with TemporaryDirectory() as tmp:
            with patch.object(waveforms, "geometry", wraps=waveforms.geometry) as make, \
                 patch.object(trials, "evaluate", wraps=trials.evaluate) as run:
                worker(Path(tmp), arms, codes, seed, 0, [250])
                self.assertEqual(make.call_count, 2)
                self.assertEqual(run.call_count, 4)  # rescue, adapted, power14 and the shared first pass
                worker(Path(tmp), arms, codes, seed, 0, [250])
                self.assertEqual(run.call_count, 4)
            reports = {}
            result = merge(Path(tmp), arms, codes, {seed: 0}, [250], reports)
            self.assertEqual(reports, {(seed, name, 250): 0 for name in ("wide", "cascade")})
            self.assertEqual(len(result), len(arms))
            self.assertTrue(all(row[3] == 0. for row in result.values()))

    def test_reconstruction_grid(self):
        with TemporaryDirectory() as tmp:
            arms = ["known", "oz"]
            codes = release(arms)[1]
            grid = {"known": [245, 250], "oz": [245, 310, 340]}
            worker(Path(tmp), arms, codes, 4800022, 0, grid)
            result = merge(Path(tmp), arms, codes, {4800022: 0}, grid)
            self.assertEqual(len(result), 5)
            self.assertTrue(all(row[3] == 0. for row in result.values()))

    def test_cost_nodes(self):
        from plot_curves import cost_nodes
        arms = dict.fromkeys(("dec24", "joint", "cascade", "wide"), [220, 225, 235])
        loads = range(20)
        table = {}
        for name, grid in arms.items():
            for s in loads:
                for db in grid:
                    row = np.zeros(len(COLUMNS))
                    row[:2] = [.08 if db == 220 or name == "wide" else .02, .01]
                    time = 2. if name == "dec24" else 1.
                    if name == "cascade":
                        time = 3.5 if s < 2 and db == 225 else 1.
                    row[COLUMNS.index("seconds")] = time
                    table[s, name, db] = row
        lines = cost_nodes({n: n for n in arms}, table, loads, arms, resample(loads, table, arms, draws=10))
        self.assertIn("| cascade | 2.25 | 1.000% | 1.25 | 3.50 | 2.25 | 2.35 |", lines)
        self.assertIn("| wide | open | open | open | open | open | open |", lines)

    def test_analysis(self):
        from plot_curves import write
        loads = {n: 250 for n in range(4)}
        grid = [230, 250, 270]
        labels = {name: name for name in (*MAIN, "oz", "joint", *DESIGNS)}
        table = {}
        for s in loads:
            for name in labels:
                for i, db in enumerate(grid):
                    row = np.zeros(len(COLUMNS))
                    row[:3] = [.11-.05*i, .01, .11-.05*i]
                    table[s, name, db] = row
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reports = {(s, name, x): 249+s for s in loads for name in ("wide", "cascade") for x in grid}
            write(directory, labels, table, loads, grid, reported=reports)
            import csv
            with (directory/"scores.csv").open() as f:
                sample = next(r for r in csv.DictReader(f) if r["arm"] == "cascade")
                self.assertEqual([float(sample[k]) for k in ("reported_bias", "reported_mae", "reported_exact")], [.5, 1., .25])
            report = (directory/"summary.md").read_text()
            self.assertIn("2.540", report)
            self.assertIn("≈0.16", report)
            self.assertIn("At 2.70 dB on the same 4 frames", report)
            self.assertIn("| oz | 1.000% | 1.000% | 1.000% |", report)
            for name in ("energy-k250", "gains-k250", "paper-k250"):
                self.assertTrue((directory/f"{name}.pdf").read_bytes().startswith(b"%PDF"))
            self.assertIn("| Best fixed blind alternative less cascade |", report)
            self.assertIn("| wide less cascade |", report)
            self.assertIn("Within 2× joint (dB)", report)
            self.assertEqual(len((directory/"scores.csv").read_text().splitlines()), 1+len(labels)*len(grid))

    def test_recording_scheduler(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"jobs/048_interference"
            path.mkdir(parents=True)
            script = path/"curves.sh"
            script.write_bytes((JOB/"curves.sh").read_bytes())
            (path/"curves.py").touch()
            (root/"uv.lock").touch()
            for name, cmd in {"module": ":", "uv": 'if [[ "$*" == *manifest* ]]; then printf "336 %064d\\n" 1; fi',
                              "qsub": 'echo "$*" >> calls; echo "123[].pbs"'}.items():
                stub = root/name
                stub.write_text("#!/bin/bash\n"+cmd+"\n")
                stub.chmod(0o755)
            env = dict(PATH=str(root)+":/usr/bin:/bin", UV_PROJECT_ENVIRONMENT="/path/uv")
            for mode in ("plan", "submit"):
                subprocess.run(["bash", str(script), mode], env=env, check=True, cwd=root, capture_output=True)
                if mode == "plan":
                    self.assertFalse((root/"calls").exists())
            logs = root/"results/dec48_interference/cluster/logs"
            a, b = (logs/"calls").read_text().splitlines()
            self.assertIn("-J 1-336 ", a)
            self.assertIn("CURVE_STAGE=worker", a)
            self.assertIn("UV_PROJECT_ENVIRONMENT=/path/uv", a)
            self.assertIn("depend=afterok:123[].pbs", b)
            self.assertIn("CURVE_STAGE=merge", b)
            self.assertNotIn("-J ", b)
            uv = root/"uv"
            uv.write_text('#!/bin/bash\nprintf "%s\\n%s" "$PWD" "$*" > command\n')
            env.update(PBS_O_WORKDIR=str(logs), PBS_JOBID="123[5].pbs", PBS_ARRAY_INDEX="5", CURVE_RELEASE="x")
            for mode in ("worker", "merge"):
                env["CURVE_STAGE"] = mode
                subprocess.run(["bash", str(script)], env=env, cwd=logs, check=True)
                path, call = (root/"command").read_text().splitlines()
                self.assertEqual(Path(path).resolve(), root.resolve())
                self.assertIn(f"curves.py {mode} --index {5 if mode == 'worker' else 0}", call)
