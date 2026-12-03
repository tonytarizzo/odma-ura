"""Mock PBS dependency checks for primary-only, fresh joint, and isolated follow-on submission."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


class Submission(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.main, self.new = self.root / 'v2', self.root / 'v3'
        for destination in (self.main, self.new):
            job = destination / 'jobs' / HERE.name
            job.mkdir(parents=True)
            for name in ('study.py', 'analyze.py', '044_matched.sh', 'submit.sh'):
                (job / name).write_bytes((HERE / name).read_bytes())
        self.log = self.root / 'calls'
        binary = self.root/'bin'
        binary.mkdir()
        (binary/'uv').write_text('#!/bin/sh\nexit 0\n')
        (binary/'qsub').write_text('#!/usr/bin/env python3\nimport json, sys, os\nfrom pathlib import Path\n'
                                   'p = Path(os.environ["SCHEDULER_CALLS"])\n'
                                   'with p.open("a") as h: h.write(json.dumps(sys.argv[1:]) + "\\n")\n'
                                   'suffix = "[]" if "-J" in sys.argv else ""\n'
                                   'print(f"{len(p.read_text().splitlines())}{suffix}.server")\n')
        (binary/'uv').chmod(0o755)
        (binary/'qsub').chmod(0o755)
        self.env = {**os.environ, 'PATH': f'{binary}:{os.environ["PATH"]}', 'SCHEDULER_CALLS': str(self.log)}
        self.env.pop('UV_PROJECT_ENVIRONMENT', None)

    def submit(self, *args, ok=True):
        result = subprocess.run(['bash', str(self.new/'jobs'/HERE.name/'submit.sh'), *args], cwd=self.new,
                                capture_output=True, text=True, env=self.env)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return [json.loads(s) for s in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_primary_and_joint(self):
        primary = self.submit()
        self.assertEqual(len(primary), 6)
        self.log.unlink()
        combined = self.submit('--with-tin')
        self.assertEqual(len(combined), 9)
        self.assertEqual(combined[:6], primary)
        self.assertEqual([a[a.index('-J')+1] for a in combined if '-J' in a], ['1-12']*4 + ['1-256', '1-16', '1-256'])
        for i in range(1, len(combined)):
            pred = f'{i}{"[]" if "-J" in combined[i-1] else ""}.server'
            self.assertIn(f'depend=afterok:{pred}', combined[i])

    def test_new_follow_on(self):
        rows = self.submit('--tin-after', '912.server', str(self.main))
        self.assertEqual(len(rows), 3)
        for row, dep in zip(rows, ['912.server', '1[].server', '2[].server']):
            self.assertIn(f'depend=afterok:{dep}', row)
        result = Path('results/dec44_matched')
        for part in ('scout','confirm'):
            self.assertEqual((self.new/result/part).readlink(), self.main/result/part)
        self.assertFalse((self.main/result).exists())
        self.log.unlink()
        self.assertEqual(self.submit('--with-tin', ok=False), [])
        self.assertEqual(self.submit('--tin-complete', str(self.main), ok=False), [])
        (self.main/result).mkdir(parents=True)
        (self.main/result/'analysis.json').write_text('{}')
        rows = self.submit('--tin-complete', str(self.main))
        self.assertEqual(len(rows), 3)
        self.assertNotIn('-W', rows[0])

    def test_existing_results_preserved(self):
        dest = self.new/'results/dec44_matched/scout'
        dest.mkdir(parents=True)
        self.assertEqual(self.submit('--tin-after', '912.server', str(self.main), ok=False), [])
        self.assertTrue(dest.is_dir())
        self.assertFalse(dest.is_symlink())


if __name__=='__main__':
    unittest.main()
