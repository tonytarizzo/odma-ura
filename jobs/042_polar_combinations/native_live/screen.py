"""Fused local-constraint routing and a real-arithmetic AM-GM bound for its signed correction."""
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
from innovation_dual import components,score_fields
from native_model import conditional_update,shift_occupancy
from native_serial import OnlineMoments
from projected import ranks


def coeffs(struct,n):
    weights={}
    for _,ix in struct['packed']:
        w=ix.shape[1]
        if w not in weights:weights[w]=np.zeros(n)
        np.add.at(weights[w],ix.ravel(),1/w)
    block=[ix for ix,_ in struct['blocks']]
    return ([(w,np.flatnonzero(a),a[a!=0]) for w,a in weights.items()],np.concatenate(block),np.cumsum([0]+[len(ix) for ix in block[:-1]]))


def bound(z,coeff):
    weights,order,starts=coeff;v=np.zeros_like(z)
    for w,ix,weight in weights:v[:,ix]+=abs(z[:,ix])**w*weight
    return np.log1p(np.add.reduceat(v[:,order],starts,axis=1)).sum(axis=1)


def correction(t,z,lc,struct):
    sums=np.ones((len(t),len(struct['blocks'])))
    for group,ix in struct['packed']:sums[:,group]+=np.prod(z[:,ix],axis=-1)
    ill=sums<1e-6;sums[ill]=1.;val=np.log(sums)
    for row,g in zip(*np.nonzero(ill)):
        ix,words=struct['blocks'][g];val[row,g]=logsumexp((1.-2*words)@t[row,ix])-math.log(len(words))-lc[row,ix].sum()
    return val.sum(axis=1)


def fused(law,struct,screen,limit):
    pos,amp,fixed=law.pos,law.amp,law.constant;P=law.P
    coeff=coeffs(struct,pos.shape[1]) if screen else None
    order=np.argsort(-law.pi.sum(axis=1),kind='stable') if screen else np.arange(P)
    values=np.full(P,-np.inf);upper=np.full(P,np.inf);folds=np.empty((P,8));threshold=-np.inf;hits=0;best=np.empty(0)
    for start in range(0,P,128):
        ids=order[start:start+128];at=pos[ids];a=amp[ids];g=at%8;w=law.pi[ids[:,None],g]
        scale=(1-1/P)/(law.sums[g]-w);own=1/P-scale*w;mu=scale*law.mean[at]+own*a*fixed
        v=law.noise+(law.h-1)*(scale*law.energy[at]+own*a*a-mu**2);t=a*(law.raw[at]-(law.h-1)*mu)/v
        lc=np.logaddexp(t,-t)-math.log(2.);terms=lc.copy();terms[:,fixed]=t[:,fixed];terms-=a*a/(2*v)
        base=terms.sum(axis=1);z=np.tanh(t)
        for k in range(8):folds[ids,k]=base-np.sum(terms,axis=1,where=g==k)
        if screen:
            upper[ids]=base+bound(z,coeff);mask=upper[ids]+1e-8>=threshold
            if not mask.any():continue
            pm=ids[mask];values[pm]=base[mask]+correction(t[mask],z[mask],lc[mask],struct);hits+=len(pm)
            best=np.concatenate((best,values[pm]))
            if len(best)>=limit:
                best=np.partition(best,-limit)[-limit:];threshold=float(best.min())
        else:
            values[ids]=base+correction(t,z,lc,struct);hits+=len(ids)
    law.pi=shift_occupancy(folds,law.h);law.sums=law.pi.sum(axis=0);law.energy.fill(0.);law.mean.fill(0.)
    for lo in range(0,P,128):
        hi=min(lo+128,P);at=pos[lo:hi];a=amp[lo:hi];w=law.pi[np.arange(lo,hi)[:,None],at%8]
        np.add.at(law.energy,at.ravel(),(w*a*a).ravel());np.add.at(law.mean,at[:,fixed].ravel(),(w[:,fixed]*a[:,fixed]).ravel())
    return values,upper,hits


def finite():
    rng=np.random.default_rng(42872);n=0
    for keys in [(0,1,2,3,4),(0,1,2,3,4,5,6,7),(1,2,4,8,16,31)]:
        st=components(tuple(keys));coef=coeffs(st,len(keys))
        words=[]
        for blocks in itertools.product(*(patterns for _,patterns in st['blocks'])):
            bits=np.zeros(len(keys))
            for (ix,_),b in zip(st['blocks'],blocks,strict=True):bits[ix]=b
            words.append(1-2*bits)
        signs=np.asarray(words)
        for scale in (0.,.2,1.,4.,50.):
            t=rng.normal(size=(40,len(keys)))*scale;plain,full=score_fields(t,st);z=np.tanh(t);u=bound(z,coef)
            assert np.max(full-plain-u)<1e-7
            np.testing.assert_allclose(full,logsumexp(t@signs.T,axis=1)-math.log(len(signs)),atol=1e-8)
            c=correction(t,z,np.logaddexp(t,-t)-math.log(2.),st);np.testing.assert_allclose(c,full-plain,atol=1e-9);n+=len(t)
    return n


def main():
    out=ROOT/'results/dec42_study/native/screen';out.mkdir(exist_ok=False)
    files=[Path(__file__),HERE/'projected.py',HERE/'screen_design.md',HERE.parent/'innovation_dual.py']
    write(out/'freeze.json',dict(sources={p.name:digest(p) for p in files},finite=finite()));rows=[]
    modes=['old','dense','screen']
    for i,seed in enumerate(range(7101,7113)):
        s,_,_=frame(seed);m=s.model;fixed=np.array(m.keys,dtype=object)==0;limit=s.k+5;rec={}
        vals={};upper=None;weights={};qs={};llrs={}
        for k in modes[i%3:]+modes[:i%3]:
            start=time.perf_counter();components.cache_clear();st=components(tuple(m.keys))
            law=OnlineMoments(m.positions,m.amplitudes,fixed,m.n,s.y,s.noise_var,s.k)
            if k=='old':score=ranks(law,st,None);conditional_update(law);hits=m.p
            else:
                score,u,hits=fused(law,st,k=='screen',limit)
                if k=='screen':upper=u
            queue=np.argsort(-score,kind='stable')[:limit];duration=time.perf_counter()-start
            weights[k]=law.pi;vals[k]=score;qs[k]=queue;llrs[k]=np.stack([law.llr(p) for p in queue])
            rec[k]=dict(seconds=duration,hits=hits)
        for k in modes[1:]:
            assert np.array_equal(qs['old'],qs[k]);np.testing.assert_allclose(weights['old'],weights[k],atol=1e-11,rtol=0)
            np.testing.assert_allclose(llrs['old'],llrs[k],atol=1e-11,rtol=0)
        np.testing.assert_allclose(vals['old'],vals['dense'],atol=1e-8,rtol=0)
        margin=float(np.min(upper-vals['old']));assert margin>=-1e-8
        rec['margin']=margin;rows.append(rec);write(out/f'frame_{seed}.json',dict(seed=seed,metrics=rec));print(seed,flush=True)
    totals={k:{v:sum(r[k][v] for r in rows) for v in ('hits','seconds')} for k in modes}
    passes={a:totals[a]['seconds']<=.9*totals[b]['seconds'] and sum(r[a]['seconds']<r[b]['seconds'] for r in rows)>=8 for a,b in [('dense','old'),('screen','dense')]}
    res=dict(totals=totals,minimum_bound_slack=min(r['margin'] for r in rows),passes=passes);write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':main()
