"""Shorten a paid high-load native queue by the number of filled slots."""
import argparse
import hashlib
import itertools
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,counts,digest,read,write,frame
import framework.polar_held_interference as held
from framework.polar_two_raw import finish
from framework.polar_tractable import Work
from native_serial import OnlineMoments


def stop(j,h0,d):return d>0 and j>=h0-d+5


def finite():
    n=0
    for h in range(1,5):
        for sequence in itertools.product((0,1),repeat=h+5):
            seen=np.cumsum(sequence);old=min([i+1 for i,v in enumerate(seen) if v==h]+[h+5]);expected=old
            for i,d in enumerate(seen[:old]):
                if d and i+1>=h+5-d:expected=i+1;break
            assert expected==min([i+1 for i,d in enumerate(seen[:old]) if stop(i+1,h,d)]+[old]);n+=1
    return n


def native(s,short):
    start=time.perf_counter();m=s.model;r=s.y.copy();work=Work(m);accepted={};all_words=set();rounds=[];trace=[];calls=0;weighted=0
    fixed=np.array(m.keys,dtype=object)==0
    for step in range(30):
        h=s.k-len(accepted)
        if not h:break
        density=m.code.n/m.n;high=h>1 and (density==1 or -(h-1)*math.log1p(-density)>=math.log(2.));current=[];issued=0
        if high:law=OnlineMoments(m.positions,m.amplitudes,fixed,m.n,r,s.noise_var,h);weighted+=1
        for p in work.patterns(r,h+5):
            llr=law.llr(p) if high else 2*m.amplitudes[p]*r[m.positions[p]]/(s.noise_var+(h-1)/m.n)
            pay,_=m.code.decode_list(llr);issued+=1;calls+=1;legal=[m.word(p,u) for u in pay];all_words.update(legal)
            if legal and legal[0] not in accepted:
                w=legal[0];accepted[w]=step;current.append(w)
                if high:
                    p0,x=m.symbols(w);r[m.positions[p0]]-=x;law.identify(p0)
                if len(accepted)==s.k:break
            if high and short and stop(issued,h,len(current)):break
        trace.append([issued,len(current),h-len(current)]);rounds.append(len(current))
        if not current:break
        if not high:
            for w in current:
                p,x=m.symbols(w);r[m.positions[p]]-=x
    return accepted,dict(calls=calls,rounds=rounds,held_rounds=weighted,trace=trace,seconds=time.perf_counter()-start,
                         valid_ids=sorted(all_words),residual_sha256=hashlib.sha256(r.tobytes()).hexdigest())


def run(panel,lo,hi):
    out=ROOT/'results/dec42_study/native'/panel;out.mkdir(exist_ok=False)
    files=(Path(__file__),HERE/'shorten_design.md',HERE.parent/'native_serial.py')
    write(out/'freeze.json',dict(seeds=[lo,hi],sources={p.name:digest(p) for p in files},finite=finite()))
    rows=[]
    for seed in range(lo,hi+1):
        s,truth,g=frame(seed);row={}
        for k in (('old','short') if seed%2 else ('short','old')):
            start=time.perf_counter()
            with patch.object(held,'native',lambda t:native(t,k=='short')):a,m=held.prefix(s)
            action,meta=finish(s,a,m);paid=g+time.perf_counter()-start;assert meta['complete']
            row[k]=dict(**counts(action,truth),all_in=paid,calls=meta['native']['calls'],rounds=meta['native']['trace'],
                        continuation_calls=meta['continuation']['actual_scl_calls'],native=sorted(meta['native_accepted']))
            if k=='old' and panel=='short_dev':
                old=read(out.parent/f'development/online_{seed}.json');assert dict(row[k]['action'])==dict(old['raw']['action']) and row[k]['calls']==old['prefix']['native_calls']
                assert row[k]['native']==[w for w,c in old['native']['action']]
        rows.append(row);write(out/f'frame_{seed}.json',dict(seed=seed,y=hashlib.sha256(s.y.tobytes()).hexdigest(),arms=row));print(seed,flush=True)
    d=[r['old']['misses']-r['short']['misses'] for r in rows];times=[r['short']['all_in']/r['old']['all_in'] for r in rows]
    totals={k:{v:sum(r[k][v] for r in rows) for v in ('misses','false','all_in','calls','continuation_calls')} for k in rows[0]}
    f=totals['short']['false']-totals['old']['false'];tc=totals['short']['all_in']/totals['old']['all_in'];nc=totals['short']['calls']/totals['old']['calls']
    accuracy=sum(d)>0 and sum(v>0 for v in d)>=2 and sum(d)-max(d)>0 and f<=0 and tc<=1.2
    efficiency=sum(d)>=0 and f<=0 and min(d)>=-1 and nc<=.9 and np.median(times)<=.95 and tc<=.95
    res=dict(totals=totals,deltas=d,median_time_ratio=float(np.median(times)),accuracy=bool(accuracy),efficiency=bool(efficiency));write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('lo',type=int);p.add_argument('hi',type=int);a=p.parse_args();run(a.panel,a.lo,a.hi)
