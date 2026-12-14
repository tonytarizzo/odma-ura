"""Physical two-word proposal channels and bounded joint count seeds after DEC-35."""

from collections import Counter
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from baselines.polar import PolarCode
from framework.polar_count_feedback import support_completion
from framework.polar_count_growth import run as count_growth
from framework.polar_full_pattern import CountBank

MODES=('provisional','immediate','conventional','raw')


def logcosh(field):
    return np.logaddexp(field,-field)-math.log(2.)


def select_word(s,bank,counts,residual):
    variance=s.noise_var+(s.k-counts.total())/s.model.n
    free=np.asarray(s.model.keys)!=0
    def score(word):
        idx,values=bank.atoms[word]
        field=2*(residual[idx][free]+values[free])*values[free]/variance
        return -float(np.logaddexp(0.,-field).sum()),word
    return min(counts,key=score)


def ratios(z,b,variance,amp,fixed):
    """Log f(z ∓ b)/f(z). Only actual overlaps with p need a mixture correction."""
    linear=b*z/variance
    half=b*b/(2*variance)
    plus,minus=linear-half,-linear-half
    active=amp!=0
    if np.any(active):
        a=amp[active]/variance
        field,offset=z[active]*a,b[active]*a
        deterministic=fixed[active]
        const=np.where(deterministic,field,logcosh(field))
        plus[active]+=np.where(deterministic,field-offset,logcosh(field-offset))-const
        minus[active]+=np.where(deterministic,field+offset,logcosh(field+offset))-const
    return plus,minus


def mixture_query(s,z,p,variance):
    model=s.model
    amp=np.zeros(model.n); fixed=np.zeros(model.n,dtype=bool)
    amp[model.positions[p]]=model.amplitudes[p]
    nonrandom=np.asarray(model.keys)==0
    fixed[model.positions[p,nonrandom]]=True
    scores=np.empty(model.p)
    for start in range(0,model.p,128):
        end=min(start+128,model.p)
        indices=model.positions[start:end]
        plus,minus=ratios(z[indices],model.amplitudes[start:end],variance,amp[indices],fixed[indices])
        terms=np.logaddexp(plus,minus)-math.log(2.)
        terms[:,nonrandom]=plus[:,nonrandom]
        scores[start:end]=terms.sum(axis=1)
    q=int(np.argmax(scores))
    idx=model.positions[q]
    plus,minus=ratios(z[idx],model.amplitudes[q],variance,amp[idx],fixed[idx])
    return q,plus-minus


def strongest(model,residual,exclude=None):
    score=np.abs(residual[model.positions]).sum(axis=1)
    if exclude is not None: score[exclude]=-np.inf
    return int(np.argmax(score))


def plain(s,r,p,h):
    return 2*s.model.amplitudes[p]*r[s.model.positions[p]]/(s.noise_var+max(h-1,0)/s.model.n)


def restored(s,bank,r,word):
    ix,values=bank.atoms[word]
    z=r.copy(); z[ix]+=values
    return z


def fit(bank,counts):
    output,meta=bank.refit(counts)
    if not meta['converged']:
        raise RuntimeError('CountBank refit did not converge')
    return output


def added(bank,counts,new):
    fresh,_=bank.extend(new)
    return fit(bank,counts) if fresh else counts.copy()


def pair_readout(bank,counts,w,v,second):
    incumbent=fit(bank,counts)
    best=counts; bound=bank.objective(bank.vector(counts)); winning=None
    if v is not None:
        for u in second:
            pair=counts.copy()
            pair[w]-=1; pair[v]+=1; pair[u]+=1
            pair=+pair
            value=bank.objective(bank.vector(pair))
            if value>bound:
                best,bound,winning=pair,value,u
    chosen=incumbent
    if winning is not None:
        alternative=fit(bank,best)
        if bank.objective(bank.vector(alternative))>bank.objective(bank.vector(incumbent)):
            chosen=alternative
    return chosen,dict(best_initial_pair=winning,changed_basin=chosen!=incumbent)


def search(s,baseline,meta,mode):
    if mode not in MODES or not meta['complete']: raise ValueError('Require complete DEC-35 base and declared mode')
    a=Counter(dict(meta['cancellation_action']))
    h=s.k-a.total()
    if not a or h==0:
        return dict(baseline),dict(eligible=False,bank=meta['bank'],queries=[],h=h)
    start=time.perf_counter()
    m=s.model
    bank=CountBank(s,meta['bank'])
    r=s.y-bank.matrix@bank.vector(a)
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    assert np.array_equal(code.information,m.code.information)
    queries=[]
    def decode(p,llr):
        t=time.perf_counter()
        payload,metric=code.decode_list(llr)
        words=[m.word(p,x) for x in payload]
        queries.append(dict(pattern=p,llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),ids=words,
                            list_metrics=metric.tolist(),seconds=time.perf_counter()-t))
        return words
    signed=mode in ('provisional','immediate')
    w=None; v=None; temp=None; pair=None
    if signed:
        w=select_word(s,bank,a,r)
        p=m.split(w)[0]; z=restored(s,bank,r,w)
        q,first_llr=mixture_query(s,z,p,s.noise_var+(h-1)/m.n)
    else:
        q=strongest(m,r)
        first_llr=plain(s,r,q,h)
    first=decode(q,first_llr)
    if mode=='provisional':
        bank.extend(first)
        v=first[0] if first else None
        if v is not None:
            ix,values=bank.atoms[v]
            z[ix]-=values
        second=decode(p,plain(s,z,p,h+(v is None)))
        bank.extend(second)
        final,pair=pair_readout(bank,a,w,v,second)
    else:
        temp=added(bank,a,first)
        now=s.y-bank.matrix@bank.vector(temp)
        left=s.k-temp.total()
        if mode=='immediate':
            if temp[w]:
                now=restored(s,bank,now,w); left+=1
        elif mode=='conventional' and temp:
            w=select_word(s,bank,temp,now)
            p=m.split(w)[0]
            now=restored(s,bank,now,w); left+=1
        else:
            p=strongest(m,now,q if temp==a else None)
        second=decode(p,plain(s,now,p,left))
        final=added(bank,temp,second)
    out,completion=support_completion(s,final,bank.words)
    return dict(out),dict(eligible=True,h=h,w=w,v=v,queries=queries,fit=sorted(final.items()),completion=completion,
                          bank=bank.words,intermediate=None if temp is None else sorted(temp.items()),pair=pair,seconds=time.perf_counter()-start)


def run(scenario,*,mode='provisional'):
    tick=time.perf_counter()
    baseline,meta=count_growth(scenario)
    output,extra=search(scenario,baseline,meta,mode)
    return output,dict(baseline=meta,search=extra,complete=True,total_seconds=time.perf_counter()-tick)
