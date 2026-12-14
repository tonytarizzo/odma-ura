"""Use expected multiplicity on a bounded pair list to order a full-alphabet conditional search."""
from collections import Counter
import time
import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from collision import pair_ratio
from pair_orbits import decode,physical_pairs


def first_member(pairs,scores):
    weight=np.exp(scores-logsumexp(scores));counts=Counter()
    for pair,q in zip(pairs,weight,strict=True):
        for w in pair:counts[w]+=float(q)
    return min(counts,key=lambda w:(-counts[w],w))


def discover(s,m):
    start=time.perf_counter();model=s.model;act=Counter(dict(m['cancellation_action']));h=s.k-act.total()
    if h<2:return None
    bank=CountBank(s,m['bank']);r=s.y-bank.matrix@bank.vector(act)
    v=s.noise_var+(h-2)/model.n;constant=np.array(model.keys,dtype=object)==0;scores=np.empty(model.p)
    for lo in range(0,model.p,128):
        at=model.positions[lo:lo+128];a=model.amplitudes[lo:lo+128]
        scores[lo:lo+128]=pair_ratio(a*r[at]/v,a*a/(2*v),constant).sum(1)
    p=int(scores.argmax());a=model.amplitudes[p];at=model.positions[p]
    ch=np.stack([-(r[at]-sign*a)**2/(2*v) for sign in (2,0,0,-2)],axis=1)
    hist,_,_=decode(model.code,ch,256,quotient=True);pairs=physical_pairs(model,p,ch,hist,8)
    logw=[]
    for w,u in pairs:
        _,x=model.symbols(w);_,y=model.symbols(u)
        logw.append(-np.sum((r[at]-x-y)**2)/(2*v)+(np.log(2.) if u!=w else 0.))
    return dict(p=p,pairs=pairs,residual=r[at],v=v,first=first_member(pairs,np.array(logw)),
                seconds=time.perf_counter()-start)


def finish(s,out,m,state,mode):
    start=time.perf_counter();trace=dict(calls=0,accepted_pair=None)
    if state is None:return out,{**m,'pair_member':trace}
    model=s.model;p=state['p'];r=state['residual'];a=model.amplitudes[p];v=state['v']
    code=PolarCode(model.b,model.code.n,model.code.crc_bits,4096)
    if not np.array_equal(code.information,model.code.information):raise ValueError("Incompatible polar layout")
    w=state['pairs'][0][0] if mode=='first' else state['first']
    def conditioned(other):
        _,x=model.symbols(other);payloads,_=code.decode_list(2*a*(r-x)/v)
        trace['calls']+=1
        return [model.word(p,u) for u in payloads]
    partners=conditioned(w)
    if partners:
        other=partners[0]
        if mode=='oneway' or w in conditioned(other):
            fit=Counter(dict(m['cancellation_action']));pair=(w,other)
            bank=CountBank(s,set(m['bank']).union(pair))
            possibles=[bank.refit(f) for f in (fit,fit+Counter(pair))]
            assert all(info['converged'] for _,info in possibles)
            best=max((f for f,_ in possibles),key=lambda f:bank.objective(bank.vector(f)))
            out,complete=support_completion(s,best,bank.words);trace['accepted_pair']=pair
            m={**m,'bank':bank.words,'cancellation_action':sorted(best.items()),'support_completion':complete}
    trace.update(seconds=time.perf_counter()-start,seed_member=w,first_returned=partners)
    return dict(out),{**m,'pair_member':trace}
