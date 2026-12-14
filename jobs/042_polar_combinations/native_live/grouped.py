"""Re-accumulate the unchanged two placement models by disjoint physical resource folds."""
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,read,write,frame
from framework.polar_serial_repair import SerialMoments
from framework.polar_conditional_serial import _occupancy, update


def grouped_scores(terms,groups):
    keys=8*np.arange(len(terms),dtype=np.int32)[:,None]+groups
    bins=np.bincount(keys.ravel(),weights=terms.ravel(),minlength=8*len(terms)).reshape(len(terms),8)
    full=terms.sum(axis=1)
    return full,full[:,None]-bins


class GroupedMoments(SerialMoments):
    def __init__(self,pos,amp,constant,n,raw,noise,h):
        self.pos,self.amp,self.constant=pos,amp,constant
        self.raw,self.noise,self.h=raw,noise,h;self.P=len(pos)
        if not np.any(~constant) or h<2 or self.P<2:raise ValueError('Need multi-chip code, positive remaining interference and several placements')
        self.identified=set();self.known_mean=np.zeros(n);self.known_energy=np.zeros(n)
        self.mean=np.zeros(n);self.energy=np.zeros(n)
        self.pass_once(False,n)

    def pass_once(self,tagged,n):
        ranks=np.empty(self.P);folds=np.empty((self.P,8));base=self.noise+(self.h-1)/n
        for lo in range(0,self.P,128):
            hi=min(self.P,lo+128);at=self.pos[lo:hi];a=self.amp[lo:hi];g=at%8
            if tagged:
                w=self.pi[np.arange(lo,hi)[:,None],g];scale=(1-1/self.P)/(self.sums[g]-w);own=1/self.P-scale*w
                mu=scale*self.mean[at]+own*a*self.constant
                v=self.noise+(self.h-1)*(scale*self.energy[at]+own*a*a-mu**2)
                if np.any(v<self.noise-1e-13):raise ArithmeticError('Invalid tagged nuisance variance')
                field=a*(self.raw[at]-(self.h-1)*mu)/v
            else:
                v=base;field=a*self.raw[at]/v
            terms=np.logaddexp(field,-field)-math.log(2.);terms[:,self.constant]=field[:,self.constant];terms-=a*a/(2*v)
            ranks[lo:hi],folds[lo:hi]=grouped_scores(terms,g)
        self.pi=_occupancy(folds,self.h);self.sums=self.pi.sum(axis=0);self.energy.fill(0.);self.mean.fill(0.)
        for lo in range(0,self.P,128):
            hi=min(self.P,lo+128);at=self.pos[lo:hi];a=self.amp[lo:hi];w=self.pi[np.arange(lo,hi)[:,None],at%8]
            self.energy+=np.bincount(at.ravel(),weights=(w*a*a).ravel(),minlength=n)
            ix=self.constant;self.mean+=np.bincount(at[:,ix].ravel(),weights=(w[:,ix]*a[:,ix]).ravel(),minlength=n)
        return ranks


def group_update(law):return law.pass_once(True,len(law.energy))


def finite():
    rng=np.random.default_rng(44162);cases=0
    for m,n in [(1,3),(4,8),(129,99)]:
        t=rng.normal(size=(m,n));g=rng.integers(0,8,size=(m,n));r,f=grouped_scores(t,g)
        np.testing.assert_allclose(r,t.sum(1),atol=1e-12)
        for i in range(m):
            for k in range(8):np.testing.assert_allclose(f[i,k],sum(t[i,j] for j in range(n) if g[i,j]!=k),atol=1e-12);cases+=1
    return cases


def all_llrs(law,lo,hi):
    at=law.pos[lo:hi];a=law.amp[lo:hi];g=at%8;w=law.pi[np.arange(lo,hi)[:,None],g];s=(1-1/law.P)/(law.sums[g]-w);own=1/law.P-s*w
    mu=s*law.mean[at]+own*a*law.constant;v=law.noise+(law.h-1)*(s*law.energy[at]+own*a*a-mu*mu)
    return 2*a*(law.raw[at]-(law.h-1)*mu)/v


def first():
    out=ROOT/'results/dec42_study/native/grouped_first';out.mkdir(exist_ok=False)
    files=(Path(__file__),HERE/'grouped_design.md',ROOT/'framework/polar_conditional_serial.py')
    write(out/'freeze.json',dict(finite=finite(),sources={p.name:digest(p) for p in files}));rows=[]
    for seed in range(7101,7113):
        s,_,_=frame(seed);m=s.model;fix=np.array(m.keys,dtype=object)==0;times={};states={};rank={};checks={}
        for k in (('old','grouped') if seed%2 else ('grouped','old')):
            start=time.perf_counter();cpu=time.process_time()
            law=(SerialMoments if k=='old' else GroupedMoments)(m.positions,m.amplitudes,fix,m.n,s.y.copy(),s.noise_var,s.k)
            pre={a:getattr(law,a).copy() for a in ('pi','mean','energy','sums')}
            rank[k]=(update if k=='old' else group_update)(law);times[k]=dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu);states[k]=(pre,law)
        q={k:np.argsort(-r,kind='stable')[:105] for k,r in rank.items()};assert np.array_equal(q['old'],q['grouped'])
        def mx(a,b):return float(np.max(np.abs(a-b)))
        checks['rank']=mx(*rank.values());a,b=states['old'][1],states['grouped'][1]
        for v in ('pi','mean','energy','sums'):
            checks['initial_'+v]=mx(states['old'][0][v],states['grouped'][0][v]);checks['updated_'+v]=mx(getattr(a,v),getattr(b,v))
        checks['llr']=max(mx(all_llrs(a,i,min(i+128,m.p)),all_llrs(b,i,min(i+128,m.p))) for i in range(0,m.p,128))
        val=0.
        for p in [q['old'][0],q['old'][0]]:
            for law in (a,b):law.raw[m.positions[p]]-=m.amplitudes[p];law.identify(int(p))
            val=max(val,max(mx(a.llr(j),b.llr(j)) for j in q['old']))
        checks['identified_llr']=val
        assert all(x<=(1e-10 if k in ('llr','identified_llr','rank') else 1e-11) for k,x in checks.items())
        row=dict(seed=seed,times=times,max_error=checks);rows.append(row);write(out/f'frame_{seed}.json',row);print(seed,flush=True)
    sums={k:{v:sum(r['times'][k][v] for r in rows) for v in ('wall','cpu')} for k in ('old','grouped')}
    wins=sum(r['times']['grouped']['wall']<r['times']['old']['wall'] for r in rows)
    res=dict(totals=sums,wins=wins,maximum={k:max(r['max_error'][k] for r in rows) for k in rows[0]['max_error']},
             passed=sums['grouped']['wall']<=.85*sums['old']['wall'] and wins>=8);write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':first()
