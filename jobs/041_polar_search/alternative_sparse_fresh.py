"""Independent full-receiver trials for the frozen packed sparse intermediate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from alternative_development import ROOT
from alternative_sparse_cache import prefix
from alternative_sparse_packed import terminal
from alternative_receiver import context,wide,post
from legal_hull_scl import query
from legal_repair import BASE,metrics,input_snapshot
from rollback_frames import geometry,make_frame

NAMES=('base','ordinary512','hull','wide','sparse','wide_sparse')


def dispatch_bound():
    # Bound the extra Python call, flag and callbacks outside Capture's own timing. Instrument the no-work path.
    from unittest.mock import patch
    from alternative_sparse_cache import Capture
    from baselines.polar import PolarCode
    cap=Capture();code=cap.factory(4,16,4,8);cap.arm=False;v=np.zeros(16)
    reps=10000; samples=[]
    with patch.object(PolarCode,'decode_list',lambda self,x:None):
        for _ in range(9):
            t=time.perf_counter()
            for k in range(reps):code.decode_list(v)
            dispatch=(time.perf_counter()-t)/reps
            t=time.perf_counter()
            for k in range(reps):
                cap.reset(dict(mode='memo_raw128',sweep=0,queries=k,actual_scl_calls=k,cache_hits=0,bank_size=0,
                               output_count=0,elapsed_seconds=time.perf_counter()-t))
            samples.append((dispatch,(time.perf_counter()-t)/reps))
    # Ten times the largest observed *whole* call, including loop work and timer reads, for a conservative charge.
    return [10*max(x[i] for x in samples) for i in range(2)]


def dispatch_audit(dev):
    path=dev/'dispatch.json'
    if path.exists():return json.loads(path.read_bytes())
    dispatch,callback=dispatch_bound();paid=callbacks=0
    for seed in range(7101,7229):
        r=json.loads((BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())['arms']['count_growth']['meta']
        paid+=r['actual_scl_calls'];callbacks+=len(r['queries'])//25+len(r['sweeps'])
    extra=dispatch*paid+callback*callbacks
    cost=json.loads((dev/'summary.json').read_bytes())['stage']
    check=cost['packed_cached']+extra<=.8*min(cost['hull_cached']+extra,cost['ordinary512'])
    result=dict(per_paid=dispatch,per_callback=callback,paid=paid,callbacks=callbacks,extra_seconds=extra,
                ratio=(cost['packed_cached']+extra)/min(cost['hull_cached']+extra,cost['ordinary512']),passes=check)
    path.write_text(json.dumps(result,indent=2));return result


def matched(seed):
    start=time.perf_counter()
    s,labels=make_frame(geometry(seed)[0],seed,0);truth=Counter(labels);setup=time.perf_counter()-start
    base,old,cap=prefix(s)
    stats=cap.stats();eligible=sum(v for _,v in old['cancellation_action'])==s.k-1;cost=Counter();proposals={}
    prefix_sec=old['total_seconds']
    if eligible:
        t=time.perf_counter();p,llr,fit=context(s,old); cost['context']=time.perf_counter()-t
        t=time.perf_counter();paths,narrow=cap.query(s,p,llr);cost['raw']=time.perf_counter()-t
        seq=['sparse','ordinary512','hull','wide']
        for n in seq[seed%4:]+seq[:seed%4]:
            t=time.perf_counter()
            if n=='sparse':
                gained,diag=terminal(s,p,llr,paths);proposals[n]=narrow+gained
            elif n=='hull':proposals[n]=narrow+query(s,p,llr,paths,True)['accepted']
            else:proposals[n]=wide(s,p,llr,512 if n=='ordinary512' else 4096)
            cost[n]=time.perf_counter()-t
        proposals['wide_sparse']=proposals['wide']+gained
        source=dict(pattern=p,llr=hashlib.sha256(llr.tobytes()).hexdigest(),combinations=diag['combinations'],admitted=gained)
    else:source={}
    arms={};stats=cap.stats()
    for n in NAMES:
        counts=Counter(base);bank=set(old['bank'])
        if eligible and n!='base':
            t=time.perf_counter(); counts,detail=post(s,old,fit,proposals[n]);cost['post_'+n]=time.perf_counter()-t
            counts=Counter(counts);bank=set(detail['bank'])
        if any(c<=0 or int(c)!=c for c in counts.values()) or counts.total()>s.k:
            raise ValueError('Invalid complete count action')
        arms[n]=dict(**metrics(counts,truth),bank_misses=sum(v for w,v in truth.items() if w not in bank),
                     output=sorted(counts.items()),proposal=proposals.get(n,[]))
    return dict(seed=seed,eligible=eligible,input=input_snapshot(s),labels=labels,arms=arms,source=source,setup=setup,
                native_calls=old['native']['calls'],rollback_batches=len(old['rollback_batches']),
                progress_callbacks=len(old['continuation']['queries'])//25+len(old['continuation']['sweeps']),
                continuation_calls=old['continuation']['actual_scl_calls'],prefix_seconds=prefix_sec,capture=stats,cost=dict(cost))


def evaluate(rows,dispatch):
    total={n:{m:sum(r['arms'][n][m] for r in rows) for m in ('misses','false','bank_misses')} for n in NAMES}
    cost=sum((Counter(r['cost']) for r in rows),Counter())
    extra=sum(dispatch['per_paid']*r['continuation_calls']+dispatch['per_callback']*r['progress_callbacks'] for r in rows)
    surcharge=sum(r['capture']['capture_seconds'] for r in rows)+cost['raw']+extra
    times={'sparse':cost['sparse']+surcharge,'hull':cost['hull']+surcharge,'ordinary512':cost['ordinary512']}
    inter=all(total['sparse'][k]<=total[n][k] for k in ('misses','false') for n in ('hull','ordinary512'))
    inter &= times['sparse']<=.8*min(times['hull'],times['ordinary512'])
    diff={n:[r['arms'][n]['misses']-r['arms']['sparse']['misses'] for r in rows] for n in ('hull','ordinary512','wide')}
    wide=[r['arms']['wide']['misses']-r['arms']['wide_sparse']['misses'] for r in rows]
    shared=sum(r['prefix_seconds'] for r in rows)+cost['context']
    wrapped={n:shared+v+cost['post_'+n] for n,v in times.items()}
    # Shared prefix already paid the measured capture overhead. Subtract it once for the cached arms.
    measured_capture=sum(r['capture']['capture_seconds'] for r in rows)+extra
    wrapped={n:v-measured_capture for n,v in wrapped.items()}
    wrapped['wide']=shared-measured_capture+cost['wide']+cost['post_wide']
    wrapped['wide_sparse']=shared+cost['raw']+cost['sparse']+cost['wide']+cost['post_wide_sparse']
    return dict(frames=len(rows),eligible=sum(r['eligible'] for r in rows),totals=total,stage_seconds=times,full_seconds=wrapped,
                all_costs=dict(cost),prefix_seconds=sum(r['prefix_seconds'] for r in rows),captures=sum(r['capture']['captures'] for r in rows),
                hits=sum(r['capture']['hits'] for r in rows),sparse_comparison={n:dict(net=sum(ds),improved=sum(v>0 for v in ds),
                worsened=sum(v<0 for v in ds),leave_best=sum(ds)-max(ds)) for n,ds in diff.items()},
                wide_augmentation=dict(net=sum(wide),improved=sum(v>0 for v in wide),worsened=sum(v<0 for v in wide),
                                       leave_best=sum(wide)-max(wide)),intermediate=bool(inter))


def run(out,dev,start,stop):
    if not json.loads((dev/'summary.json').read_bytes())['intermediate']:
        raise ValueError('The frozen development gate has not passed')
    if not 972001<=start<stop<=972065:raise ValueError('Outside declared reserved cohort')
    dispatch=dispatch_audit(dev)
    if not dispatch['passes']:raise ValueError('Conservative dispatch overhead fails the speed gate')
    here=Path(__file__).parent
    out.mkdir(parents=True,exist_ok=True)
    files=['alternative_sparse_cost_design.md','alternative_sparse_design.md','alternative_sparse_packed.py',
           'alternative_sparse_cache.py','alternative_receiver.py','alternative_sparse.py',Path(__file__).name]
    receipt=json.dumps({f:hashlib.sha256((here/f).read_bytes()).hexdigest() for f in files},sort_keys=True)
    (out/'dispatch.json').write_text(json.dumps(dispatch,sort_keys=True))
    manifest=out/'sources.json'
    if manifest.exists() and manifest.read_text()!=receipt:raise ValueError('Sources changed')
    if not manifest.exists():manifest.write_text(receipt)
    for seed in range(start,stop):
        p=out/f'frame_{seed}.json'
        if p.exists():continue
        r=matched(seed);p.write_text(json.dumps(r));print(seed,round(r['prefix_seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--dev',type=Path)
    p.add_argument('--start',type=int,default=972001);p.add_argument('--stop',type=int,default=972065);p.add_argument('--summary',action='store_true')
    a=p.parse_args()
    if a.summary:
        rows=[json.loads((a.out/f'frame_{seed}.json').read_bytes()) for seed in range(972001,972065)]
        summary={k:evaluate(v,json.loads((a.out/'dispatch.json').read_bytes())) for k,v in [('first32',rows[:32]),('next32',rows[32:]),('all',rows)]}
        (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
    else:run(a.out,a.dev,a.start,a.stop)
