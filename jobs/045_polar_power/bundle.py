"""Package the pinned Job 044 source and its completed design pilots with the Job 045 matrix."""
import argparse
import hashlib
from importlib import import_module
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
base=import_module('jobs.044_polar_matched.bundle')
run=import_module('jobs.045_polar_power.run')


def build(target):
    versions,release=run.releases()
    old_grid=run.study.plan(4,versions['receiver_release'])
    if len(old_grid)!=14 or not run.tin_threshold.passed(versions):
        raise ValueError("Expected the original frozen Job 044 design and qualified supplemental control")
    pilots=set()
    for stage in range(4):
        pilots.update(run.study.path(seed,db) for seed in run.study.SCOUT for db in run.study.plan(stage,versions['receiver_release']))
    pilots.update(run.tin_control.OUT/f'{seed}.json' for seed in run.tin_control.SEEDS)
    members=pilots | {ROOT/'jobs/042_polar_combinations'/p for p in ('paper_soft.py','paper_native.py')}
    for suffix in ('*.py','*.md','*.sh'):
        members.update(HERE.glob(suffix))
    with TemporaryDirectory() as tmp:
        prior=Path(tmp)/'044.tar.gz'
        base.build(prior)
        with tarfile.open(prior,'r:gz') as old, tarfile.open(target,'x:gz') as new:
            for m in old:
                new.addfile(m,old.extractfile(m))
            for p in sorted(members):
                if p.is_symlink() or not p.is_file():
                    raise ValueError(f"Expected a regular source or frozen pilot: {p}")
                new.add(p,arcname=p.relative_to(ROOT),recursive=False)
    print(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {target} ({target.stat().st_size:,} bytes)")
    print(f"Job 045 release {release}; {len(pilots)} Job 044 design receipts; zero confirmation rows")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    build(p.parse_args().archive)
