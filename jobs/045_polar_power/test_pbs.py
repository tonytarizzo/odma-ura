"""Exercise the real Job 045 shell entry points against a recording scheduler and runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
JOB = 'jobs/045_polar_power'


class PowerSubmission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'bundle root'
        job = self.root / JOB
        job.mkdir(parents=True)
        for name in ('submit.sh', '045_replay.sh', '045_scout.sh', '045_power.sh', '045_merge.sh'):
            shutil.copyfile(HERE / name, job / name)
        (job / 'run.py').touch()
        (job / 'replay.py').touch()
        bin_path = self.root / 'bin'
        bin_path.mkdir()
        self.trace = self.root / 'trace'
        self.trace.touch()
        for name in ('module', 'uv', 'qsub'):
            path = bin_path / name
            path.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
with open(os.environ['MOCK_CALLS'], 'a') as out:
    out.write(json.dumps([name, *sys.argv[1:]])+'\\n')
if name == 'qsub':
    stage = Path(sys.argv[-1]).stem
    if stage == os.environ.get('FAIL_QSUB'):
        sys.exit(23)
    print({'045_replay':'300[].pbs', '045_scout':'301[].pbs', '045_power':'302[].pbs', '045_merge':'303.pbs'}[stage])
if name == 'uv':
    sys.exit(int(os.environ.get('UV_STATUS', '0')))
''')
            path.chmod(0o755)
        self.env = {**os.environ, 'PATH': f'{bin_path}:{os.environ["PATH"]}', 'MOCK_CALLS': str(self.trace),
                    'PBS_O_WORKDIR': str(self.root), 'PBS_JOBID': '301.pbs'}
        for key in ('UV_PROJECT_ENVIRONMENT', 'PBS_ARRAY_INDEX', 'FAIL_QSUB', 'UV_STATUS'):
            self.env.pop(key, None)

    def call(self, script, **extra):
        self.trace.write_text('')
        result = subprocess.run(['bash', f'{JOB}/{script}'], cwd=self.root, env=self.env | extra, capture_output=True, text=True)
        calls = [json.loads(line) for line in self.trace.read_text().splitlines()]
        return result, calls

    def test_submit(self):
        result, calls = self.call('submit.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, [['module', 'load', 'miniforge/3'], ['uv', 'sync', '--frozen'],
                                ['qsub', '-J', '1-16', f'{JOB}/045_replay.sh'],
                                ['qsub', '-W', 'depend=afterok:300[].pbs', '-J', '1-12', f'{JOB}/045_scout.sh'],
                                ['qsub', '-W', 'depend=afterok:301[].pbs', '-J', '1-256', f'{JOB}/045_power.sh'],
                                ['qsub', '-W', 'depend=afterok:302[].pbs', f'{JOB}/045_merge.sh']])
        result, calls = self.call('submit.sh', UV_PROJECT_ENVIRONMENT='/rds/work env')
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in calls[2:]:
            self.assertEqual(call[1:3], ['-v', 'UV_PROJECT_ENVIRONMENT=/rds/work env'])

    def test_rejected_submission_stops_descendants(self):
        for name, count in [('045_replay', 1), ('045_scout', 2), ('045_power', 3), ('045_merge', 4)]:
            result, calls = self.call('submit.sh', FAIL_QSUB=name)
            self.assertEqual(result.returncode, 23, result.stderr)
            self.assertEqual(sum(c[0] == 'qsub' for c in calls), count)
        result, calls = self.call('submit.sh', UV_STATUS='8')
        self.assertEqual(result.returncode, 8)
        self.assertEqual(len(calls), 2)

    def test_replay_worker(self):
        result, calls = self.call('045_replay.sh', PBS_ARRAY_INDEX='16')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[-1], ['uv', 'run', '--no-sync', 'python', f'{JOB}/replay.py', '16'])
        result, calls = self.call('045_replay.sh', PBS_ARRAY_INDEX='17')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_pbs_workers(self):
        for script, index, args in [('045_scout.sh', '1', ['scout', '1']), ('045_scout.sh', '12', ['scout', '12']),
                                    ('045_power.sh', '256', ['shard', '256']), ('045_merge.sh', None, ['merge'])]:
            env = {'PBS_ARRAY_INDEX': index} if index else {}
            result, calls = self.call(script, **env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(calls, [['module', 'load', 'miniforge/3'], ['uv', 'run', '--no-sync', 'python', f'{JOB}/run.py', *args]])
        for script, index in [('045_scout.sh', '13'), ('045_power.sh', '0'), ('045_power.sh', '257')]:
            result, calls = self.call(script, PBS_ARRAY_INDEX=index)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(calls, [])
        result, _ = self.call('045_power.sh', PBS_ARRAY_INDEX='2', UV_STATUS='41')
        self.assertEqual(result.returncode, 41)


if __name__ == '__main__':
    unittest.main()
