"""Paid, observation-selected joint search on collision panel."""
import argparse
from collections import Counter
import time
import numpy as np
from scipy.special import logsumexp

from frames import OUT,PANELS,counts,frame,read,write
from baselines.polar import PolarCode
from framework.polar_tractable import bits,integer
from framework.polar_full_pattern import CountBank
from framework.polar_count_feedback import support_completion
from framework.polar_terminal_scan import finish as scan
from framework.polar_rate_challenge import finish as challenge
from pair_orbits import decode,physical_pairs
from collision import pair_ratio


def finite():
    rng=np.random.default_rng(196);checked=0
    for b,n,c in ((2,8,4),(3,16,4),(4,8,0)):
        code=PolarCode(b,n,c,128);u=np.array([bits(w,b) for w in range(2**b)])
        enc=code.encode(u)
        for _ in range(4):
            ch=rng.normal(size=(n,4));ch[:,2]=ch[:,1];ch-=logsumexp(ch,axis=1,keepdims=True)
            for quotient in (False,True):
                payloads,metrics,_=decode(code,ch,2**(2*b),quotient=quotient)
                obs={tuple(integer(v) for v in pair):val for pair,val in zip(payloads,metrics,strict=True)}
                expected={}
                for i in range(2**b):
                    for j in range(i if quotient else 0,2**b):
                        sym=(enc[i]<<1)|enc[j]
                        expected[i,j]=-ch[np.arange(n),sym].sum()-float(quotient and i!=j)*np.log(2.)
                assert set(obs)==set(expected)
                np.testing.assert_allclose(list(obs.values()),[expected[k] for k in obs],atol=2e-12,rtol=1e-12);checked+=len(obs)
    print(checked,'exhaustive ordered and unordered pair metrics',flush=True)


def apply(s,truth,out,m,p,r,h,mode):
    start=time.perf_counter();model=s.model;at=model.positions[p];a=model.amplitudes[p];v=s.noise_var+(h-2)/model.n
    ch=np.stack([-(r[at]-a*sign)**2/(2*v) for sign in (2,0,0,-2)],axis=1)
    hist,cost,work=decode(model.code,ch,512 if mode=='ordered512' else 256,quotient=mode=='orbit256')
    pairs=physical_pairs(model,p,ch,hist,8)
    fitted=Counter(dict(m['cancellation_action']));bank=CountBank(s,m['bank']);bank.extend(w for pair in pairs for w in pair)
    seeds=[fitted+Counter(pair) for pair in pairs]
    seed=max(seeds,key=lambda x:bank.objective(bank.vector(x)))
    trial=[bank.refit(x) for x in (fitted,seed)]
    assert all(stats['converged'] for _,stats in trial)
    best=max((x for x,_ in trial),key=lambda x:bank.objective(bank.vector(x)))
    action,_=support_completion(s,best,bank.words)
    return dict(**counts(action,truth),pairs=pairs,seconds=time.perf_counter()-start,entries=work['entries'])


def stage(seed):
    orig=read(OUT/'collision'/f'{seed}.json');base=orig['arms']['base'];h=orig['h']
    if h<2:return dict(seed=seed,h=h,arms={k:base for k in ('base','ordered256','ordered512','orbit256')})
    pref=read(OUT/'development'/f'prefix_{seed}.json');d=pref['prefix']['held'];s,truth,_=frame(seed)
    out,m=scan(s,dict(d['output']),{k:d[k] for k in ('cancellation_action','bank','complete')})
    out,m=challenge(s,out,m);assert sorted(out.items())==[tuple(y) for y in base['action']]
    act=Counter(dict(m['cancellation_action']));bank=CountBank(s,m['bank']);r=s.y-bank.matrix@bank.vector(act)
    t=time.perf_counter();p=orig['arms']['mixture']['pattern'];constant=np.array(s.model.keys,dtype=object)==0
    v=s.noise_var+(h-2)/s.model.n;val=[]
    for lo in range(0,s.model.p,128):
        a=s.model.amplitudes[lo:lo+128];at=s.model.positions[lo:lo+128]
        val.extend(pair_ratio(a*r[at]/v,a*a/(2*v),constant).sum(1))
    assert np.argmax(val)==p;rank=time.perf_counter()-t
    keys=['ordered256','ordered512','orbit256'];keys=keys[seed%3:]+keys[:seed%3]
    arms={k:apply(s,truth,out,m,p,r,h,k) for k in keys}
    return dict(seed=seed,h=h,rank_seconds=rank,pattern=p,arms={'base':base,**arms})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['finite','dev']);a=p.parse_args()
    if a.task=='finite':finite()
    else:
        out=OUT/'pair';out.mkdir(exist_ok=True)
        for seed in PANELS['development']:
            write(out/f'{seed}.json',stage(seed));print(seed,flush=True)
