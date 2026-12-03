"""K250 paired power study. Energy arguments and file names use hundredths of a dB."""
import argparse
from collections import Counter
from importlib import import_module
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
rx = import_module("jobs.045_polar_power.receivers")
import study
import tin_control
import tin_threshold

OUT = ROOT / "results/dec45_power"
SCOUT = range(1146000, 1146012)
COARSE = [170, 220, 270, 320, 370, 420, 470, 520, 570, 620, 720, 820, 1020]
GROUP = np.arange(16384) * 3 // 16384


def releases():
    old = tin_control.version()
    h = hashlib.sha256(json.dumps(old, sort_keys=True).encode())
    for path in (HERE/"run.py", HERE/"receivers.py", ROOT/"jobs/042_polar_combinations/paper_soft.py",
                 ROOT/"jobs/042_polar_combinations/paper_native.py", ROOT/"uv.lock"):
        h.update(path.read_bytes())
    return old, h.hexdigest()


def put(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Conflicting immutable result: {path}")
    else:
        study.save(path, value)


def address(stage, seed, db, power):
    return OUT / stage / str(seed) / f"{power}-{db}.json"


def refine(summaries, old_grid):
    """Keep all anchors; resolve every observed threshold straddle on a grid of at most 0.10 dB."""
    grid = set(COARSE) | set(old_grid)
    users = 250 * len(summaries)
    for power in rx.POWERS:
        for arm in rx.ARMS:
            diff = [20*sum(s['misses'][power][arm][i] for s in summaries)-users for i in range(len(COARSE))]
            for a,b,lo,hi in zip(COARSE[:-1], COARSE[1:], diff[:-1], diff[1:], strict=True):
                if lo == 0 or hi == 0 or (lo<0) != (hi<0):
                    grid.update(range(a, b, 10))
    return sorted(grid)


def geometry_hashes(model):
    return dict(positions=study.digest(model.positions), information=study.digest(model.code.information),
                amplitudes=study.digest(model.amplitudes))


def verify(row, stage, seed, db, power, release):
    if (row['stage'],row['seed'],row['db'],row['power'],row['release']) != (stage,seed,db,power,release):
        raise ValueError("Mismatched Job 045 receipt")
    labels = row['labels']
    if len(labels)!=250 or set(row['arms'])!=set(rx.ARMS) or row['platform'] not in ('pbs','smoke'):
        raise ValueError("Incomplete source, receiver set or platform")
    for a in row['arms'].values():
        action = dict(a['action'])
        if len(action)!=len(a['action']) or a['metrics']!=study.summary(labels,a['action'],GROUP):
            raise ValueError("Returned-action score mismatch")
        if not math.isfinite(a['seconds']) or a['seconds']<=0 or not a['host']:
            raise ValueError("Invalid geometry-inclusive cost")
        if any(type(n) is not int or n<0 for n in a['calls_by_width'].values()) or sum(a['calls_by_width'].values())!=a['calls']:
            raise ValueError("Invalid SCL cost")


def from_legacy(seed, db, hashes, labels, versions):
    base = json.loads(study.path(seed,db).read_text())
    study.check(base,seed,db,versions['receiver_release'])
    extra = json.loads((tin_threshold.OUT/str(seed)/f'{db}.json').read_text())
    tin_threshold.checked(extra,base,versions)
    if base['hashes']!=hashes or base['labels']!=labels:
        raise ValueError("Cross-job replay failed on the shared three-power waveform")
    prior = {}
    for name in ('complex_native','transfer38','shortlist_native'):
        shortlist = name=='shortlist_native'
        a = extra['arm'] if shortlist else base['arms'][name]
        work = {'128':a['calls'] if shortlist else a['native_calls']}
        if name=='transfer38':
            work['128']+=a['continuation_scl128']
            work.update({'512':a['rollback_scl512'],'4096':a['terminal_queries']+int(a['rate_challenge'])})
        prior[name] = dict(action=a['action'],metrics=a['metrics'],calls=sum(work.values()),calls_by_width=work,
                           seconds=a['seconds']+(extra if shortlist else base)['geometry_seconds'],
                           host='PBS Job 044 supplemental worker' if shortlist else base['host'],origin='044')
    return prior


def trial(stage, seed, grid, old_grid, versions, release):
    platform = 'pbs' if os.environ.get('PBS_JOBID') else 'smoke'
    host = socket.gethostname()
    powers = rx.POWERS if seed%2==0 else tuple(reversed(rx.POWERS))
    for power in powers:
        pending = []
        for db in grid:
            p = address(stage,seed,db,power)
            if p.exists():
                row = json.loads(p.read_text())
                verify(row,stage,seed,db,power,release)
                if platform != row['platform']:
                    raise ValueError("Use separate PBS and local smoke directories")
            else:
                pending.append(db)
        if not pending:
            continue
        model, geometry_seconds = rx.setup(seed,power)
        static = geometry_hashes(model)
        for db in pending:
            scenario, imag, labels = rx.observe(model,seed,db)
            hashes = dict(**static, real=study.digest(scenario.y), imaginary=study.digest(imag))
            reused = stage=='confirm' and power=='three' and db in old_grid
            arms = from_legacy(seed,db,hashes,labels,versions) if reused else {}
            for j in range(len(rx.ARMS)):
                arm = rx.ARMS[(seed+j)%len(rx.ARMS)]
                if arm in arms:
                    continue
                start=time.perf_counter()
                counts,meta=rx.run_arm(arm,scenario,imag)
                elapsed=time.perf_counter()-start
                if study.digest(scenario.y)!=hashes['real'] or study.digest(imag)!=hashes['imaginary']:
                    raise ValueError(f"{arm} modified the physical samples")
                pairs=sorted(counts.items())
                arms[arm]=dict(action=pairs,metrics=study.summary(labels,pairs,GROUP),seconds=geometry_seconds+elapsed,
                               calls=meta['calls'],calls_by_width=meta['calls_by_width'],host=host,origin='045')
            row=dict(stage=stage,seed=seed,db=db,power=power,release=release,platform=platform,hashes=hashes,labels=labels,arms=arms)
            verify(row,stage,seed,db,power,release)
            study.save(address(stage,seed,db,power),row)


def verify_pair(rows):
    a,b=rows
    if a['labels']!=b['labels'] or any(a['hashes'][k]!=b['hashes'][k] for k in ('positions','information','imaginary')):
        raise ValueError("Power arms have different source, support, polar ordering or imaginary noise")


def scout_summary(seed, release, platform):
    misses = {power:{arm:[] for arm in rx.ARMS} for power in rx.POWERS}
    for db in COARSE:
        rows=[]
        for power in rx.POWERS:
            row=json.loads(address('scout',seed,db,power).read_text())
            verify(row,'scout',seed,db,power,release)
            if row['platform']!=platform:
                raise ValueError("Wrong scout platform")
            rows.append(row)
            for arm in rx.ARMS:
                misses[power][arm].append(row['arms'][arm]['metrics']['list_misses'])
        verify_pair(rows)
    return dict(seed=seed,release=release,platform=platform,misses=misses)


def confirm_grid(old_grid, release, platform):
    summaries=[]
    for seed in SCOUT:
        s=json.loads((OUT/'scout_summaries'/f'{seed}.json').read_text())
        if (s['seed'],s['release'],s['platform'])!=(seed,release,platform):
            raise ValueError("Incompatible pilot grid")
        summaries.append(s)
    return refine(summaries,old_grid)


def legacy(seed, old_grid, versions, platform):
    # Require a matching Job 045 marker before reusing timed Job 044 confirmation rows.
    marker=OUT/'legacy_seed'/f'{seed}.json'
    if not marker.exists() and (study.path(seed,old_grid[0]).parent.exists() or (tin_threshold.OUT/str(seed)).exists()):
        raise ValueError("Unexpected existing Job 044 confirmations without their Job 045 provenance marker. Run in a separate clean Git checkout.")
    put(marker,dict(seed=seed,platform=platform,versions=versions))
    study.trial(seed,old_grid,versions['receiver_release'])
    tin_threshold.trial(seed,old_grid,versions)


def merge(grid, old_grid, versions, release, platform):
    import subprocess
    for seed in SCOUT:
        put(OUT/'scout_summaries'/f'{seed}.json',scout_summary(seed,release,platform))
    subprocess.run([sys.executable,str(study.HERE/'analyze.py')],check=True)
    subprocess.run([sys.executable,str(study.HERE/'tin_threshold.py'),'merge'],check=True)
    subprocess.run([sys.executable,str(study.HERE/'readback.py')],check=True)
    data={}
    expected=set()
    for seed in study.CONFIRM:
        for power in rx.POWERS:
            model,_=rx.setup(seed,power)
            static=geometry_hashes(model)
            for db in grid:
                path=address('confirm',seed,db,power)
                expected.add(path)
                row=json.loads(path.read_text())
                verify(row,'confirm',seed,db,power,release)
                s,imag,labels=rx.observe(model,seed,db)
                hashes=dict(**static,real=study.digest(s.y),imaginary=study.digest(imag))
                if row['hashes']!=hashes or row['labels']!=labels or row['platform']!=platform:
                    raise ValueError(f"Source, noise or platform mismatch at {path}")
                if power=='three':
                    verify_pair((json.loads(address('confirm',seed,db,'equal').read_text()),row))
                    if db in old_grid:
                        cached=from_legacy(seed,db,hashes,labels,versions)
                        if any(row['arms'][name]!=value for name,value in cached.items()):
                            raise ValueError(f"Job 044 result changed at {path}")
                for name,a in row['arms'].items():
                    data[seed,db,power,name]=dict(metrics=a['metrics'],seconds=a['seconds'],host=a['host'],
                                                 calls=a['calls'],calls_by_width=a['calls_by_width'],platform=platform)
    if set((OUT/'confirm').glob('*/*.json'))!=expected:
        raise ValueError("Unexpected confirmation files")
    put(OUT/'grid.json',dict(release=release,grid_cdb=grid,scout_seeds=list(SCOUT),confirm_seeds=list(study.CONFIRM)))
    report=import_module('jobs.045_polar_power.analysis')
    report.analyze(grid,data,list(study.CONFIRM),OUT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('scout','shard','merge'))
    p.add_argument('index',type=int,nargs='?')
    args=p.parse_args()
    platform='pbs' if os.environ.get('PBS_JOBID') else 'smoke'
    versions,release=releases()
    old_grid=study.plan(4,versions['receiver_release'])
    if old_grid != [245,250,265,270,280,290,460,470,475,485,490,500,515,520]:
        raise ValueError("Replayed Job 044 pilots selected a different confirmation grid")
    if not tin_threshold.passed(versions):
        raise RuntimeError("Job 044 pilot failed the overlap-variance gate")
    if args.phase=='merge':
        if args.index is not None: p.error('merge takes no shard')
        merge(confirm_grid(old_grid,release,platform),old_grid,versions,release,platform)
        return
    seeds=SCOUT if args.phase=='scout' else study.CONFIRM
    if args.index is None or not 1<=args.index<=len(seeds):
        p.error(f'Expected an index in 1..{len(seeds)}')
    seed=seeds[args.index-1]
    if args.phase=='scout':
        trial('scout',seed,COARSE,old_grid,versions,release)
        put(OUT/'scout_summaries'/f'{seed}.json',scout_summary(seed,release,platform))
    else:
        grid=confirm_grid(old_grid,release,platform)
        legacy(seed,old_grid,versions,platform)
        trial('confirm',seed,grid,old_grid,versions,release)


if __name__=='__main__':
    main()
