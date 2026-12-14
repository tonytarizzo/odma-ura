"""Discovery of two full messages on one unknown placement from a fitted residual."""
from collections import Counter
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank


def pair_ratio(b,k,constant):
    terms=np.logaddexp(0,np.logaddexp(2*b,-2*b)-np.log(2.)-4*k)-np.log(2.)
    return np.where(constant,2*b-4*k,terms)


def first_llr(b,k):
    return np.logaddexp(0,2*b-4*k)-np.logaddexp(0,-2*b-4*k)


def finish(s,output,meta,mode,previous=()):
    start=time.perf_counter()
    act=Counter(dict(meta['cancellation_action']));h=s.k-act.total()
    assert meta['complete'] and h>=0
    trace=dict(queries=[],pattern=None,pair_improves=False)
    if h<2:return output,{**meta,'collision':trace}
    m=s.model; bank=CountBank(s,meta['bank']);r=s.y-bank.matrix@bank.vector(act)
    v=s.noise_var+(h-2)/m.n;constant=np.array(m.keys,dtype=object)==0
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    if not np.array_equal(code.information,m.code.information):
        raise ValueError("Pair continuation requires the original code layout")
    seen=set(previous)
    def decode(p,llr):
        words,_=code.decode_list(llr);ids=[m.word(p,u) for u in words];trace['queries'].append((int(p),ids))
        return ids
    joint=[]
    if mode=='raw':
        for p in np.argsort(-np.abs(r[m.positions]).sum(axis=1),kind='stable'):
            p=int(p);llr,_=cavity_query(s,act,r,p);key=(p,llr.tobytes())
            if key in seen:continue
            seen.add(key);decode(p,llr)
            if len(trace['queries'])==2:break
    else:
        scores=np.empty(m.p)
        for lo in range(0,m.p,128):
            hi=min(lo+128,m.p);a=m.amplitudes[lo:hi]
            scores[lo:hi]=pair_ratio(a*r[m.positions[lo:hi]]/v,a*a/(2*v),constant).sum(axis=1)
        p=int(np.argmax(scores));trace['pattern']=p;at=m.positions[p];a=m.amplitudes[p]
        llr=first_llr(a*r[at]/v,a*a/(2*v)) if mode=='mixture' else cavity_query(s,act,r,p)[0]
        first=decode(p,llr)
        if first:
            w=first[0];_,x=m.symbols(w)
            second=decode(p,2*a*(r[at]-x)/v)
            joint=[(w,u) for u in second]
    all_ids=[w for _,ids in trace['queries'] for w in ids]
    bank.extend(all_ids)
    ordinary,fit=bank.refit(act);assert fit['converged']
    best=ordinary;best_score=bank.objective(bank.vector(best))
    if joint:
        seeds=[act+Counter(pair) for pair in joint]
        seed=max(seeds,key=lambda a:bank.objective(bank.vector(a)))
        other,fit=bank.refit(seed);assert fit['converged']
        if bank.objective(bank.vector(other))>best_score:
            best=other;trace['pair_improves']=True
    out,completion=support_completion(s,best,bank.words)
    trace['seconds']=time.perf_counter()-start
    return dict(out),{**meta,'cancellation_action':sorted(best.items()),'bank':bank.words,'support_completion':completion,'collision':trace}
