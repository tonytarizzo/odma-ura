"""Conditional diagonal Gaussian regret and signed bit log loss on original physical frames."""
import argparse
import copy
from collections import Counter
import numpy as np

from frames import OUT,frame,write
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import Work
from native_serial import OnlineMoments
from native_model import conditional_update


def diagonal(mom,p):
    at=mom.pos[p];a=mom.amp[p];g=at%8
    known=mom.known;extra=int(p not in known);h=mom.h;w=extra*mom.pi[p,g]
    other=(1-(len(known)+extra)/mom.P)/(mom.sums[g]-w)
    mean=(mom.known_mean[at]+extra*a*mom.constant)/mom.P+other*(mom.mean[at]-w*a*mom.constant)
    second=(mom.known_energy[at]+extra*a*a)/mom.P+other*(mom.energy[at]-w*a*a)
    return (h-1)*mean,mom.noise+(h-1)*(second-mean**2)


def assess(s,remaining,r,estimates):
    m=s.model;fix=np.array(m.keys,dtype=object)==0;mean=np.zeros(m.n);var=np.full(m.n,s.noise_var)
    for w in remaining.elements():
        p,_=m.symbols(w);a=m.amplitudes[p];at=m.positions[p]
        mean[at]+=a*fix;var[at]+=a*a*(~fix)
    rows={}
    for w in remaining.elements():
        p,x=m.symbols(w);a=m.amplitudes[p];at=m.positions[p];mu=mean[at]-a*fix;v=var[at]-a*a*(~fix)
        choices={k:diagonal(z,p) for k,z in estimates.items()}
        choices['scalar']=0.,s.noise_var+(remaining.total()-1)/m.n
        choices['oracle']=(mu,v);choices['oracle_scalar']=(mu,v.mean())
        for k,(t,u) in choices.items():
            regret=.5*np.sum(np.log(u/v)+(v+(mu-t)**2)/u-1.)
            logits=2*a*(r[at]-t)/u
            if k in estimates:np.testing.assert_allclose(logits,estimates[k].llr(p),rtol=1e-12,atol=1e-12)
            bit=np.logaddexp(0,-np.sign(x[~fix])*logits[~fix]).mean()/np.log(2.)
            rows.setdefault(k,[]).append((float(regret),float(bit)))
    return {k:dict(regret=np.mean(a,axis=0)[0],bit_loss=np.mean(a,axis=0)[1]) for k,a in rows.items()}


def run(seed,serial):
    s,truth,_=frame(seed);m=s.model;r=s.y.copy();fix=np.array(m.keys,dtype=object)==0
    def estimator():return OnlineMoments(m.positions,m.amplitudes,fix,m.n,r,s.noise_var,s.k)
    est=estimator();remaining=Counter(truth)
    if not serial:
        first=assess(s,remaining,r,{'held':est});conditional_update(est)
        update=assess(s,remaining,r,{'updated':est})
        return dict(seed=seed,n=100,scores={**first,'updated':update['updated']})
    code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128);accepted=set()
    for p in Work(m).patterns(r,s.k+5):
        words,_=code.decode_list(est.llr(p))
        if len(words):
            w=m.word(p,words[0])
            if w in accepted:continue
            accepted.add(w);_,x=m.symbols(w);r[m.positions[p]]-=x;est.identify(p)
            if len(accepted)==20:break
    wrong=(Counter(accepted)-remaining).total()
    if len(accepted)<20 or wrong:
        return dict(seed=seed,n=len(accepted),false_accepted=wrong,scores=None)
    remaining.subtract(accepted);remaining=+remaining
    saved=est.raw; frozen=OnlineMoments(m.positions,m.amplitudes,fix,m.n,s.y,s.noise_var,s.k)
    frozen.raw=saved; reduced=copy.copy(frozen);reduced.h=est.h
    return dict(seed=seed,n=remaining.total(),false_accepted=wrong,
                scores=assess(s,remaining,r,{'held_frozen':frozen,'load_only':reduced,'online':est}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['initial','serial']);a=p.parse_args()
    out=OUT/'moments'/a.mode;out.mkdir(exist_ok=True,parents=True)
    seeds=range(7101,7113) if a.mode=='serial' else range(993001,993021)
    for seed in seeds:
        write(out/f'{seed}.json',run(seed,a.mode=='serial'));print(seed,flush=True)
