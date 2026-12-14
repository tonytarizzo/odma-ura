import copy
import itertools
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,read,write,frame
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario,Work
from native_serial import native
from model import LiveMoments,Incidences


def finite():
    pos=np.array([[0,2,4],[0,1,3],[1,2,3],[0,1,4]])
    amp=np.array([[.3,.4,.7],[.2,.6,.4],[.7,.3,.5],[.4,.2,.9]])
    raw=np.array([.51,-.4,.35,-.1,.76]);noise=.21;fixed=np.array([1,0,0],bool);h=6
    est=LiveMoments(pos,amp,fixed,5,raw.copy(),noise,h,Incidences(pos,5));checks=0;known=set()
    for accepted in [None,1,1,0,2,3]:
        if accepted is not None:
            x=amp[accepted]*np.array([1,1,-1]);raw[pos[accepted]]-=x;known.add(accepted);h-=1;est.cancel(accepted,x)
        assert np.array_equal(est.raw,raw)
        if h>1:
            copy_m=LiveMoments(pos,amp,fixed,5,raw.copy(),noise,h,Incidences(pos,5),temperature=est.temp)
            np.testing.assert_allclose(est.score,copy_m.score,atol=1e-12);np.testing.assert_allclose(est.pi,copy_m.pi,atol=1e-10);checks+=2
        for p in range(len(pos)):
            llr=[]
            for j,i in enumerate(pos[p]):
                if h==1:llr.append(2*amp[p,j]*raw[i]/noise);continue
                locked=known|{p};others=set(range(4))-locked
                w={q:.25 for q in locked};z=sum(copy_m.pi[q,i%8] for q in others)
                w.update({q:(1-len(locked)/4)*copy_m.pi[q,i%8]/z for q in others})
                atoms=[]
                for q,pr in w.items():
                    loc=np.flatnonzero(pos[q]==i);a=amp[q,loc[0]] if len(loc) else 0.
                    atoms.extend((a if len(loc) and fixed[loc[0]] else sign*a,pr/2) for sign in (-1,1))
                mean=sum(x*pr for x,pr in atoms);second=sum(x*x*pr for x,pr in atoms)
                llr.append(2*amp[p,j]*(raw[i]-(h-1)*mean)/(noise+(h-1)*(second-mean**2)))
            np.testing.assert_allclose(est.llr(p),llr,atol=1e-10);checks+=3
    return checks


def first(s):
    start=time.perf_counter();m=s.model;r=s.y.copy();fixed=np.array(m.keys,dtype=object)==0
    index=Incidences(m.positions,m.n);indexed=time.perf_counter()-start
    law=LiveMoments(m.positions,m.amplitudes,fixed,m.n,r,s.noise_var,s.k,index)
    raw=Work(m).patterns(r,s.k+5);words=[];visits=0;cancel_visits=0
    for p in raw:
        pos=m.positions[p];degree=int((index.ptr[pos+1]-index.ptr[pos]).sum());visits+=degree
        pay,_=m.code.decode_list(law.llr(p))
        if len(pay):
            w=m.word(p,pay[0]);words.append(w);_,x=m.symbols(w);law.cancel(p,x);cancel_visits+=degree
    return words,dict(calls=len(raw),seconds=time.perf_counter()-start,index_seconds=indexed,query_incidence=visits,update_incidence=cancel_visits)


def main():
    out=ROOT/'results/dec42_study/native/live_first';out.mkdir(exist_ok=False)
    write(out/'freeze.json',dict(finite=finite(),sources={p.name:digest(p) for p in (Path(__file__),HERE/'model.py',HERE/'README.md')}))
    rows=[]
    for seed in range(7101,7113):
        s,truth,_=frame(seed);m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
        obs=PolarScenario(m,s.y,s.k,s.noise_var,s.sampling);row={}
        for k in (('live','online') if seed%2 else ('online','live')):
            words,meta=first(obs) if k=='live' else native(obs,'online',True)
            if k=='online':assert sorted(words)==read(out.parent/'serial_first'/f'frame_{seed}.json')['arms']['online']['ids']
            row[k]=dict(correct=len(set(words)&set(truth)),false=len(set(words)-set(truth)),calls=meta['calls'],seconds=meta['seconds'])
            row[k].update({key:meta[key] for key in ('index_seconds','query_incidence','update_incidence') if key in meta})
        rows.append(row);write(out/f'frame_{seed}.json',dict(seed=seed,arms=row));print(seed,flush=True)
    totals={k:{v:sum(r[k][v] for r in rows) for v in rows[0][k]} for k in rows[0]}
    delta=[r['live']['correct']-r['online']['correct'] for r in rows];f=totals['live']['false']-totals['online']['false']
    ratio=totals['live']['seconds']/totals['online']['seconds']
    passed=sum(delta)>=12 and sum(v>0 for v in delta)>=7 and sum(sorted(delta)[:-2])>0 and f<=2 and ratio<=2.5
    answer=dict(totals=totals,deltas=delta,ratio=ratio,passed=passed);write(out/'summary.json',answer);print(answer,flush=True)


if __name__=='__main__':main()
