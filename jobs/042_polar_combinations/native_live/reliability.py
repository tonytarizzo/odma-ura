"""Unchanged complete native decisions with the two competing-evidence diagnostics at acceptance."""
from collections import Counter
import copy
import itertools
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,read,write,frame
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import Work
from native_serial import OnlineMoments


def rivals(logsigned,sq_over_var,free,p,b,h):
    logit0=h*math.log1p(-1/p)-math.log(-math.expm1(h*math.log1p(-2.**-(b+int(math.log2(p))))))
    g0=logit0-.5*np.sum(logsigned-sq_over_var)
    g1=math.log(2.**b-1)-(np.sum(free)*math.log(2.)-np.logaddexp(0.,-logsigned[free]).sum())
    return float(g0),float(g1)


def finite():
    p=4;b=2;free=np.array([0,1,1,1],bool);a=np.array([.5,.25,.6,.1]);v=np.array([.3,.45,.2,.9]);r=np.array([-.2,.8,.3,-.4]);sign=np.array([1,1,-1,1]);w=5
    n=0
    for h in (1,2,3):
        cases=list(itertools.product(range(p*2**b),repeat=h)); absent=sum(all(q>>b!=w>>b for q in words) for words in cases)
        present=sum(w in words for words in cases);direct=math.log(absent/present)-np.log(np.exp(-.5*((r-sign*a)**2-r**2)/v)).sum()
        ts=2*sign*a*r/v;g0,g1=rivals(ts,a**2/v,free,p,b,h);np.testing.assert_allclose(g0,direct,atol=1e-12)
        avg=np.mean([np.exp(-np.dot(mask,ts[free])) for mask in itertools.product([0,1],repeat=free.sum())]);np.testing.assert_allclose(math.exp(g1),(2**b-1)*avg,atol=1e-12);n+=2
    return n


def trace(s):
    m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
    r=s.y.copy();accepted=set();records=[];calls=0;work=Work(m);fixed=np.array(m.keys,dtype=object)==0
    for step in range(30):
        h=s.k-len(accepted)
        if not h:break
        high=h>1 and -(h-1)*math.log1p(-m.code.n/m.n)>=math.log(2.);batch=[]
        if high:law=OnlineMoments(m.positions,m.amplitudes,fixed,m.n,r,s.noise_var,h)
        for ix,p in enumerate(work.patterns(r,h+5)):
            at=m.positions[p];a=m.amplitudes[p]
            llr=law.llr(p) if high else 2*a*r[at]/(s.noise_var+(h-1)/m.n)
            pay,_=m.code.decode_list(llr);calls+=1
            if not len(pay):continue
            w=m.word(p,pay[0]);
            if w in accepted:continue
            accepted.add(w);batch.append(w);_,x=m.symbols(w)
            if high:
                original=r[at].copy();r[at]=original+1.;slope=law.llr(p)-llr;r[at]=original
                g0,g1=rivals(np.sign(x)*llr,a*slope/2,~fixed,m.p,m.b,law.h)
                records.append(dict(word=w,step=step,index=ix,h=law.h,g0=g0,g1=g1,flag=bool(np.logaddexp(g0,g1)>=0)))
                r[at]-=x;law.identify(p)
            if len(accepted)==s.k:break
        if not batch:break
        if not high:
            for w in batch:
                p,x=m.symbols(w);r[m.positions[p]]-=x
    return accepted,calls,records


def main():
    out=ROOT/'results/dec42_study/native/reliability';out.mkdir(exist_ok=False)
    write(out/'freeze.json',dict(finite=finite(),sources={p.name:digest(p) for p in (Path(__file__),HERE/'reliability_design.md')}))
    summary=Counter();wins=0
    for seed in range(7113,7129):
        s,truth,_=frame(seed);words,calls,rec=trace(s);old=read(out.parent/f'development/online_{seed}.json')
        assert set(words)=={w for w,_ in old['native']['action']} and calls==old['prefix']['native_calls']
        t=set(truth);stats=Counter();
        for row in rec:
            w=row['word'];cls='true' if w in t else 'false';stats[cls]+=1
            if row['flag']:stats[cls+'_flag']+=1
            if row['g0']>=0:stats[cls+'_absent']+=1
            if row['g1']>=0:stats[cls+'_other']+=1
        stats['native_false']=len(words-t);summary.update(stats);wins+=stats['false_flag']>0
        write(out/f'frame_{seed}.json',dict(seed=seed,records=rec,counts=stats));print(seed,flush=True)
    passed=wins>=2 and summary['false_flag']>=2 and 2*summary['false_flag']>=summary['false'] and summary['true_flag']<=.05*summary['true']
    res=dict(counts=summary,false_frames=wins,passed=passed);write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':main()
