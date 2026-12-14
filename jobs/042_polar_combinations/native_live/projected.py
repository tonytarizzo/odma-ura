"""Code sign component evidence on a target-specific spatial nuisance model."""
import copy
import itertools
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,read,write,frame
from framework.polar_repetition_scl import RepetitionPolarCode
from innovation_dual import components,score_fields
from native_model import conditional_update
from native_serial import OnlineMoments


def ranks(est,struct,perm):
    out=np.empty(est.P)
    for lo in range(0,est.P,128):
        hi=min(est.P,lo+128);at=est.pos[lo:hi];a=est.amp[lo:hi];g=at%8
        w=est.pi[np.arange(lo,hi)[:,None],g];scale=(1-1/est.P)/(est.sums[g]-w);own=1/est.P-scale*w
        mean=scale*est.mean[at]+own*a*est.constant;second=scale*est.energy[at]+own*a*a
        v=est.noise+(est.h-1)*(second-mean**2);t=a*(est.raw[at]-(est.h-1)*mean)/v
        _,score=score_fields(t[:,perm] if perm is not None else t,struct)
        out[lo:hi]=score-(a*a/(2*v)).sum(axis=1)
    return out


def finite():
    pos=np.array([[0,2,4,1,3],[0,1,3,5,2],[1,2,3,4,0],[0,1,4,3,5]])
    amp=np.array([[.3,.4,.7,.1,.3],[.2,.6,.4,.5,.1],[.7,.3,.5,.2,.4],[.4,.2,.9,.2,.2]])
    keys=(0,1,2,3,4);fixed=np.array(keys)==0;raw=np.array([.51,-.4,.35,-.1,.76,.6]);noise=.21;h=3
    est=OnlineMoments(pos,amp,fixed,len(raw),raw,noise,h);struct=components(keys)
    by_payload=np.array([[(-1)**((w&x).bit_count()%2) for x in keys] for w in range(8)])
    checks=0
    for perm in [None,np.array([0,3,1,4,2])]:
        pred=ranks(est,struct,perm)
        for p in range(4):
            z=est.llr(p);at=pos[p];a=amp[p];x=raw[at].copy();raw[at]=x+1.;slope=est.llr(p)-z;raw[at]=x
            v=2*a/slope;t=z/2
            direct=logsumexp(by_payload@(t if perm is None else t[perm]))-math.log(8)-(a*a/(2*v)).sum()
            np.testing.assert_allclose(pred[p],direct,atol=1e-11);checks+=1
    return checks


def first(s,k):
    start=time.perf_counter();m=s.model;r=s.y.copy();fixed=np.array(m.keys,dtype=object)==0
    law=OnlineMoments(m.positions,m.amplitudes,fixed,m.n,r,s.noise_var,s.k)
    if k!='uncorrected':
        # Charge geometry-specific factor construction in every independently timed arm.
        components.cache_clear();struct=components(tuple(m.keys));perm=None
        if k=='rotated':
            free=np.flatnonzero(~fixed);perm=np.arange(m.code.n);perm[free]=np.random.default_rng(4287).permutation(free)
        score=ranks(law,struct,perm)
    ordinary=conditional_update(law);queue=np.argsort(-(ordinary if k=='uncorrected' else score),kind='stable')[:s.k+5]
    setup=time.perf_counter()-start;words=[]
    for p in queue:
        pay,_=m.code.decode_list(law.llr(p))
        if len(pay):
            w=m.word(p,pay[0]);words.append(w);_,x=m.symbols(w);r[m.positions[p]]-=x;law.identify(p)
    return words,set(queue),dict(calls=len(queue),seconds=time.perf_counter()-start,setup_seconds=setup)


def main():
    out=ROOT/'results/dec42_study/native/projected_first';out.mkdir(exist_ok=False)
    files=(Path(__file__),HERE/'projected_design.md',HERE.parent/'innovation_dual.py')
    write(out/'freeze.json',dict(sources={p.name:digest(p) for p in files},finite=finite()));rows=[]
    order=['uncorrected','aligned','rotated']
    for i,seed in enumerate(range(7101,7113)):
        s,truth,_=frame(seed);m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128);s=copy.copy(s);s.model=m;row={}
        for k in order[i%3:]+order[:i%3]:
            words,queue,meta=first(s,k);t=set(truth)
            row[k]=dict(correct=len(set(words)&t),false=len(set(words)-t),active=len({w>>m.b for w in t}&queue),**meta)
            if k=='uncorrected':
                old=read(out.parent/f'combined_first/frame_{seed}.json')['arms']['combined']
                assert all(row[k][key]==old[key] for key in ('calls','correct','false'))
        rows.append(row);write(out/f'frame_{seed}.json',dict(seed=seed,arms=row));print(seed,flush=True)
    totals={k:{v:sum(r[k][v] for r in rows) for v in rows[0][k]} for k in order};gates={};deltas={}
    for k in ('uncorrected','rotated'):
        d=[r['aligned']['correct']-r[k]['correct'] for r in rows];deltas[k]=d
        gates[k]=sum(d)>=12 and sum(v>0 for v in d)>=7 and sum(sorted(d)[:-2])>0 and totals['aligned']['false']<=totals[k]['false']+1
    ratio=totals['aligned']['seconds']/totals['uncorrected']['seconds'];passed=all(gates.values()) and ratio<=2
    res=dict(totals=totals,deltas=deltas,ratio=ratio,passed=passed);write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':main()
