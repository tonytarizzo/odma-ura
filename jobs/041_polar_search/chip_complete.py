"""Balanced original complete trials at fixed energy with paired physical and count audits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from chip_receiver import run,native
from chip_trial import ROOT,finite
from rollback_frames import geometry, make_frame

ARMS=('ordinary','held','wide')
FIRST={'development':(7113,7129),'fresh_a':(973001,973049),'fresh_b':(973049,973097)}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    job=Path(__file__).parent
    digest_file=ROOT/'jobs/037_polar_tractable/terminal_confirmation_inputs.json'
    old=json.loads(digest_file.read_bytes())['source_sha256']
    assert all(digest(ROOT/f)==v for f,v in old.items())
    return {p.name:digest(p) for p in (*sorted(job.glob('chip*.py')),job/'chip_design.md',job/'chip_receiver_design.md')}|old


def check_metrics(action,truth,k):
    assert all(isinstance(w,int) and 0<=w<1<<100 and type(c) is int and c>0 for w,c in action.items()) and sum(action.values())<=k
    return dict(misses=(truth-Counter(action)).total(),false=(Counter(action)-truth).total(),
        list_misses=sum(c for w,c in truth.items() if w not in action))


def frame(seed):
    tic=time.perf_counter();m,_=geometry(seed);g=time.perf_counter()-tic
    s,labels=make_frame(m,seed,0);truth=Counter(labels)
    sy=hashlib.sha256(s.y.tobytes()).hexdigest()
    arms={}
    for key in ARMS[seed%3:]+ARMS[:seed%3]:
        tic=time.perf_counter();action,meta=run(s,mode=key);wall=time.perf_counter()-tic
        assert meta['complete'] and hashlib.sha256(s.y.tobytes()).hexdigest()==sy and set(action)<=set(meta['bank'])
        ng=meta['native'];ct=Counter(ng['study_accepted'])
        arms[key]=dict(**check_metrics(action,truth,s.k),action=sorted(action.items()),seconds=wall,wall_with_geometry=wall+g,
            bank=meta['bank'],bank_missing=sum(v for w,v in truth.items() if w not in meta['bank']),native_accepted=ng['study_accepted'],
            native_misses=(truth-ct).total(),native_false=(ct-truth).total(),native_calls=ng['calls'],native_seconds=ng['seconds'],
            native_rounds=ng['rounds'],details=ng.get('study_rounds'),continuation_calls=meta['continuation']['actual_scl_calls'],
            terminal_calls=int(meta['terminal_query'] is not None))
    return dict(seed=seed,y=sy,labels=labels,geometry_seconds=g,arms=arms)


def compare(rows,other):
    delta=[r['arms'][other]['misses']-r['arms']['held']['misses'] for r in rows]
    false=sum(r['arms']['held']['false']-r['arms'][other]['false'] for r in rows)
    return dict(saved=sum(delta),wins=sum(d>0 for d in delta),ties=delta.count(0),losses=sum(d<0 for d in delta),
        leave_best=sum(delta)-max(0,*delta),false_increase=false,winning_seeds=[r['seed'] for r,d in zip(rows,delta,strict=True) if d>0],
        losing_seeds=[r['seed'] for r,d in zip(rows,delta,strict=True) if d<0],differences=delta)


def summarize(rows):
    metrics=('misses','false','list_misses','seconds','wall_with_geometry','native_misses','native_false','native_calls','native_seconds','bank_missing','terminal_calls','continuation_calls')
    result={key:{m:sum(r['arms'][key][m] for r in rows) for m in metrics} for key in ARMS}
    return dict(frames=len(rows),totals=result,pairs={k:compare(rows,k) for k in ('ordinary','wide')})


def main():
    p=argparse.ArgumentParser();p.add_argument('panel',choices=FIRST);p.add_argument('out',type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--worker',type=int);g.add_argument('--reduce',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();out=args.out
    seeds=list(range(*FIRST[args.panel]))
    if args.prepare:
        out.mkdir(parents=True,exist_ok=False)
        (out/'freeze.json').write_text(json.dumps(dict(panel=args.panel,seeds=seeds,finite=finite(),sources=sources()),indent=2));return
    freeze=json.loads((out/'freeze.json').read_bytes())
    assert freeze['seeds']==seeds and freeze['sources']==sources()
    if args.reduce:
        rows=[json.loads((out/f'frame_{s}.json').read_bytes()) for s in seeds]
        assert [r['seed'] for r in rows]==seeds and len({r['y'] for r in rows})==len(rows)
        result=summarize(rows)
        (out/'summary.json').write_text(json.dumps(result,indent=2));print(result,flush=True);return
    if not 0<=args.worker<args.workers:raise ValueError('Invalid worker')
    for seed in seeds[args.worker::args.workers]:
        path=out/f'frame_{seed}.json'
        if path.exists():raise FileExistsError(path)
        r=frame(seed)
        path.write_text(json.dumps(r,separators=(',',':')));print(seed,'complete',flush=True)


if __name__=='__main__':main()
