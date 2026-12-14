"""Build or preflight the portable Job 037 fresh terminal confirmation inputs."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(JOB))
EXP = ROOT/'results/polar_dec35_exploration_2026-11-11'
PHASE = EXP/'algebra/folded_terminal'
BASE = PHASE/'confirmation'
NAME = 'odma-terminal-037'
MANIFEST = 'job037_terminal_inputs.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def scientific_inputs():
    old = read(PHASE/'main/freeze.json')
    checks = read(BASE/'preflight.json')
    for name, expected in [*old.items(), *checks['source_and_evidence_sha256'].items()]:
        if sha(ROOT/name) != expected:
            raise ValueError(f'Input changed since its source freeze: {name}')
    return {ROOT/name for name in old.keys()|checks['source_and_evidence_sha256'].keys()} | {
        PHASE/'main/freeze.json', PHASE/'main/summary.json', PHASE/'audit/outcomes.json', PHASE/'audit/plan.json',
        BASE/'preflight.json', BASE/'provider_tests.log', BASE/'design.json', EXP/'count_growth/confirmation/audit/outcomes.json'}


def dependencies():
    import diagnose_terminal_confirmation
    from tests import polar_folded_terminal_test, polar_terminal_query_test

    files = set()
    for module in list(sys.modules.values()):
        name = getattr(module,'__file__',None)
        if name:
            path = Path(name).resolve()
            if path.is_file() and path.is_relative_to(ROOT) and '.venv' not in path.relative_to(ROOT).parts:
                files.add(path)
    files.update([Path(__file__).resolve(), JOB/'037_terminal_confirmation.sh', ROOT/'README.md',
        JOB/'README.md', ROOT/'pyproject.toml', ROOT/'uv.lock'])
    return files, diagnose_terminal_confirmation, [polar_terminal_query_test,polar_folded_terminal_test]


def encoded(obj):
    return (json.dumps(obj,indent=2,sort_keys=True)+'\n').encode()


def member(archive, name, blob, executable=False):
    info = tarfile.TarInfo(NAME+'/'+name)
    info.size,info.mode,info.mtime = len(blob),0o755 if executable else 0o644,0
    archive.addfile(info,io.BytesIO(blob))


def build(target):
    runtime,_,_ = dependencies()
    science = scientific_inputs()
    inputs = sorted((str(p.relative_to(ROOT)),sha(p)) for p in runtime|science)
    manifest = dict(phase='Fresh folded-terminal confirmation, seeds7501..7628 frame0', input_sha256=dict(inputs),
        scientific_input_files=len(science), loaded_local_or_job_files=len(runtime), driver=read(BASE/'preflight.json')['driver_sha256'])
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as gz:
        with tarfile.open(fileobj=gz,mode='w|') as archive:
            for name, checksum in inputs:
                path = ROOT/name
                blob = path.read_bytes()
                if hashlib.sha256(blob).hexdigest() != checksum:
                    raise ValueError(f'Input changed during packaging: {name}')
                member(archive,name,blob,path.suffix=='.sh')
            member(archive,MANIFEST,encoded(manifest))
    checksum = sha(target)
    with target.with_name(target.name+'.sha256').open('x') as stream:
        stream.write(f'{checksum}  {target.name}\n')
    print(json.dumps(dict(archive=str(target),sha256=checksum,files=len(inputs)+1,bytes=target.stat().st_size)))


def check():
    manifest = read(ROOT/MANIFEST)
    for name, expected in manifest['input_sha256'].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f'Bundle digest mismatch: {name}')
    runtime, driver, test_modules = dependencies()
    names = {str(p.relative_to(ROOT)) for p in runtime|scientific_inputs()}
    assert names <= manifest['input_sha256'].keys()
    # freeze performs the actual driver's input guards and copies its snapshots, before its frame loop.
    with tempfile.TemporaryDirectory(prefix='odma037_terminal_freeze_') as scratch:
        frozen = driver.freeze(Path(scratch)/'freeze_only')
        assert all(sha(ROOT/name)==value for name,value in frozen.items())
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in test_modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != 6 or not result.wasSuccessful() or result.skipped:
        raise RuntimeError('The six finite tests must all pass')
    print(json.dumps(dict(input_files=len(manifest['input_sha256']),guard_entries=len(frozen),finite_tests=result.testsRun,
        driver_sha256=sha(Path(driver.__file__)),fresh_panel_frames_generated=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build',type=Path,metavar='ARCHIVE.tar.gz')
    mode.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.check:
        check()
    else:
        build(args.build.resolve())
