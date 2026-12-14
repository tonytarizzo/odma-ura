"""Prepare, run and reconcile the frozen 64-frame complete comparison."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import legal_repair as parent
from legal_hull_scl_trial import frame,finite,summary,NAMES
from legal_hull_scl_receiver import run as experimental
from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_count_growth import run as reference
from framework.polar_full_pattern import CountBank
from framework.polar_terminal_query import run as terminal
from rollback_frames import geometry,make_frame

SEEDS=range(961001,961065)
JOB=Path(__file__).resolve().parent


def sources():
    root=parent.ROOT
    manifest=root/'jobs/037_polar_tractable/terminal_confirmation_inputs.json'
    prior=json.loads(manifest.read_bytes())['source_sha256']
    paths=[root/p for p in prior]
    paths.extend(JOB/name for name in ('legal_hull_scl.py','legal_hull.py','legal_repair.py','legal_hull_scl_receiver.py',
                       'legal_hull_scl_trial.py','legal_hull_scl_design.md','legal_hull_scl_confirmation.md',Path(__file__).name))
    result={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert all(result[name]==h for name,h in prior.items())
    return result


def extra512(s,old,labels,row):
    if not row['eligible']:
        return
    fit=Counter(dict(old['cancellation_action']))
    bank=CountBank(s,old['bank'])
    raw=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(raw[s.model.positions]).sum(axis=1)))
    llr,_=cavity_query(s,fit,raw,p)
    assert p==row['pattern'] and hashlib.sha256(llr.tobytes()).hexdigest()==row['query_sha256']
    t=time.perf_counter()
    c=PolarCode(s.model.b,s.model.code.n,s.model.code.crc_bits,512)
    payloads,_=c.decode_list(llr)
    ids=[s.model.word(p,x) for x in payloads]
    row['times']['ordinary512']=time.perf_counter()-t
    t=time.perf_counter()
    work=CountBank(s,old['bank'])
    new,_=work.extend(ids)
    counts,m=work.refit(fit) if new else (fit,None)
    assert not m or m['converged']
    action,_=support_completion(s,counts,work.words)
    row['times']['ordinary512_post']=time.perf_counter()-t
    truth=Counter(labels)
    row['arms']['ordinary512']=dict(ids=ids,action=sorted(action.items()),new_true=sorted(set(new)&truth.keys()),
            new_false=sorted(set(new)-truth.keys()),**parent.metrics(action,truth))


def cold(s,row):
    start=time.perf_counter()
    for name,fn in [('wide',lambda x:terminal(x,selector='magnitude')),('hull',experimental)]:
        action,meta=fn(s)
        assert meta['complete'] and sorted(action.items())==[tuple(q) for q in
            (row['arms'][name]['action'] if row['eligible'] else row['base_action'])]
        if row['eligible'] and name=='hull':
            assert meta['hull_query']['proposal']['ids']==row['proposals']['hull']['ids']
    return time.perf_counter()-start


def run_worker(out,worker):
    for seed in SEEDS:
        if (seed-SEEDS.start)%3!=worker:
            continue
        path=out/f'frame_{seed}.json'
        if path.exists():
            raise FileExistsError(path)
        t=time.perf_counter()
        model,_=geometry(seed)
        geometry_time=time.perf_counter()-t
        t=time.perf_counter()
        s,labels=make_frame(model,seed,0)
        source_time=time.perf_counter()-t
        t=time.perf_counter()
        counts,meta=reference(s)
        seconds=time.perf_counter()-t
        assert meta['complete']
        old=dict(action=sorted(counts.items()),bank=meta['bank'],cancellation_action=meta['cancellation_action'])
        r=frame(s,old,labels)
        extra512(s,old,labels,r)
        r.update(seed=seed,prefix_seconds=seconds,geometry_seconds=geometry_time,source_seconds=source_time,
                 snapshot=parent.input_snapshot(s),labels=labels,base_action=old['action'],base_bank=old['bank'],
                 fitted=old['cancellation_action'])
        if seed in (SEEDS.start,SEEDS.stop-1):
            r['cold_verification_seconds']=cold(s,r)
        with path.open('x') as f:
            json.dump(r,f,allow_nan=False)
        print(seed,'complete',flush=True)


def reduce(out):
    paths=[out/f'frame_{s}.json' for s in SEEDS]
    rows=[json.loads(p.read_bytes()) for p in paths]
    assert [r['seed'] for r in rows]==list(SEEDS)
    assert len({r['snapshot']['arrays']['y'] for r in rows})==len(SEEDS)
    fields=('misses','false')
    totals=Counter()
    for r in rows:
        truth=Counter(r['labels'])
        assert parent.metrics(Counter(dict(r['base_action'])),truth)==r['base']
        for arm in (*NAMES,'ordinary512'):
            v=r['arms'][arm] if r['eligible'] else r['base']
            if r['eligible']:
                assert parent.metrics(Counter(dict(v['action'])),truth)=={k:v[k] for k in fields}
            if arm=='ordinary512':
                totals.update({k:v[k] for k in fields})
    result=summary(rows)
    result['totals']['ordinary512']=totals
    result['totals']['base']=dict(sum((Counter(r['base']) for r in rows),Counter()))
    times=result['times'];g=sum(r['geometry_seconds'] for r in rows);prefix=sum(r['prefix_seconds'] for r in rows)
    result.update(geometry_seconds=g,common_prefix_seconds=prefix,seconds_with_geometry={'base':g+prefix})
    for arm in (*NAMES,'ordinary512'):
        if arm in ('hull','crc','wide_hull','wide_crc'):
            q=times['raw128']+times[arm.split('_')[-1]]+(times['wide'] if arm.startswith('wide') else 0.)
        else:
            q=times[arm]
        result['seconds_with_geometry'][arm]=g+prefix+times['setup']+q+times[arm+'_post']
    coldseeds=[r['seed'] for r in rows if 'cold_verification_seconds' in r]
    if not any(r['eligible'] and r['seed'] in coldseeds for r in rows):
        eligible=next((r for r in rows if r['eligible']),None)
        if eligible:
            seed=eligible['seed']
            s,labels=make_frame(geometry(seed)[0],seed,0)
            assert labels==eligible['labels'] and parent.input_snapshot(s)==eligible['snapshot']
            cold(s,eligible)
            coldseeds.append(seed)
    result.update(cold_verified=coldseeds,frame_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    with (out/'summary.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='frame_sha256'}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    how=ap.add_mutually_exclusive_group(required=True)
    how.add_argument('--prepare',action='store_true');how.add_argument('--worker',type=int,choices=range(3));how.add_argument('--reduce',action='store_true')
    a=ap.parse_args()
    if a.prepare:
        a.out.mkdir(parents=True,exist_ok=False)
        (a.out/'freeze.json').write_text(json.dumps(dict(source_sha256=sources(),finite=finite(),seeds=list(SEEDS)),indent=2))
    else:
        assert json.loads((a.out/'freeze.json').read_bytes())['source_sha256']==sources()
        if a.reduce:
            reduce(a.out)
        else:
            run_worker(a.out,a.worker)

if __name__=='__main__':
    main()
