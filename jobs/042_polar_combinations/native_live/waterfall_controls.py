"""Original default DEC-35 and its matched scalar-native paper adaptation on the secondary panels."""
import argparse
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,counts,digest,read,write,frame
from framework.polar_catalogue import run as catalogue
import rollback_frames


def main(panel,lo,hi):
    out=ROOT/'results/dec42_study/native'/panel
    files=[Path(__file__),HERE/'waterfall_controls.md',ROOT/'framework/polar_catalogue.py',ROOT/'jobs/037_polar_tractable/rollback_frames.py',ROOT/'framework/polar_count_feedback.py']
    write(out/'controls_freeze.json',dict(seeds=[lo,hi],db=.25,sources={p.name:digest(p) for p in files}))
    provider=rollback_frames.native
    for seed in range(lo,hi+1):
        s,t,g=frame(seed,.25);cached={}
        def observed(sub):
            start=time.perf_counter();a,meta=provider(sub);elapsed=time.perf_counter()-start
            cached.update(**counts({w:1 for w in a},t),seconds=elapsed,all_in=g+elapsed,calls=meta['calls'],rounds=meta['rounds']);return a,meta
        start=time.perf_counter()
        with patch.object(rollback_frames,'native',observed):a,m=catalogue('DEC-35',s)
        elapsed=time.perf_counter()-start;assert cached and m['continuation']['complete']
        verified=False
        if seed in (lo,hi):
            b,bm=provider(s);assert dict(cached['action'])=={w:1 for w in b} and bm['calls']==cached['calls'] and bm['rounds']==cached['rounds'];verified=True
        row=dict(seed=seed,db=.25,y=hashlib.sha256(s.y.tobytes()).hexdigest(),labels=t,geometry_seconds=g,
                 native=cached,original=dict(**counts(a,t),seconds=elapsed,all_in=g+elapsed),direct_native_replay=verified)
        write(out/f'controls_{seed}.json',row);print(seed,flush=True)


def reduce(panel,lo,hi):
    out=ROOT/'results/dec42_study/native'/panel;rows=[]
    for seed in range(lo,hi+1):
        baseline=read(out/f'controls_{seed}.json');held=read(out/f'held_{seed}.json');new=read(out/f'combined_{seed}.json')
        assert baseline['y']==held['y']==new['y'] and baseline['labels']==held['labels']==new['labels']
        rows.append(dict(native=baseline['native'],original=baseline['original'],held_magnitude=held['magnitude'],held_two=held['raw'],combined_two=new['raw']))
    totals={k:{v:sum(r[k][v] for r in rows) for v in ('misses','false','all_in')} for k in rows[0]}
    ds={k:[r[k]['misses']-r['combined_two']['misses'] for r in rows] for k in rows[0] if k!='combined_two'}
    paired={k:dict(saved=sum(d),wins=sum(v>0 for v in d),lost=sum(v<0 for v in d),ties=d.count(0),leave_best=sum(d)-max(0,*d)) for k,d in ds.items()}
    res=dict(seeds=[lo,hi],totals=totals,paired=paired);write(out/'controls_summary.json',res);print(res,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['run','reduce']);p.add_argument('panel');p.add_argument('lo',type=int);p.add_argument('hi',type=int)
    a=p.parse_args();(main if a.task=='run' else reduce)(a.panel,a.lo,a.hi)
