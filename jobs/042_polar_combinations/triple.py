"""Condition a new-placement query on a collision's three-valued signed nuisance amplitude."""
import argparse
from collections import Counter
import time
import numpy as np

from frames import OUT,frame,write
from baselines.polar import PolarCode
from framework.polar_tractable import PolarScenario,integer
from collision import pair_ratio


def tag_terms(z,a,v,fixed,companion,amp2,fix2):
    b=a*z/v;k=a*a/(2*v)
    plus=b-k;minus=-b-k
    if np.any(companion):
        i=companion;rb=z[i];u=a[i];c=amp2[i];f=fix2[i]
        common=pair_ratio(c*rb/v,c*c/(2*v),f)
        plus[i]+=pair_ratio(c*(rb-u)/v,c*c/(2*v),f)-common
        minus[i]+=pair_ratio(c*(rb+u)/v,c*c/(2*v),f)-common
    return np.where(fixed,plus,np.logaddexp(plus,minus)-np.log(2.)),plus-minus


def singleton(s,r,p,h,kind):
    m=s.model;fixed=np.array(m.keys,dtype=object)==0
    v=s.noise_var+(h-3)/m.n if kind=='mixture' else s.noise_var+(h-1)/m.n
    score=np.empty(m.p)
    col=np.full(m.n,-1,dtype=np.int16);col[m.positions[p]]=np.arange(m.code.n)
    def per(block):
        at=m.positions[block];a=m.amplitudes[block];ix=col[at];mask=(ix>=0)&(kind=='mixture')
        return tag_terms(r[at],a,v,fixed,mask,m.amplitudes[p,ix],fixed[ix])
    for lo in range(0,m.p,128):
        block=slice(lo,min(lo+128,m.p))
        score[block]=np.abs(r[m.positions[block]]).sum(1) if kind=='magnitude' else per(block)[0].sum(1)
    if kind!='magnitude':score[p]=-np.inf
    q=int(score.argmax());llr=per(q)[1]
    c=PolarCode(m.b,m.code.n,m.code.crc_bits,4096);words,_=c.decode_list(llr)
    return q,[m.word(q,u) for u in words]


def collision_placement(s,r,h):
    m=s.model;v=s.noise_var+(h-2)/m.n;fixed=np.array(m.keys,dtype=object)==0;scores=np.empty(m.p)
    for lo in range(0,m.p,128):
        at=m.positions[lo:lo+128];a=m.amplitudes[lo:lo+128]
        scores[lo:lo+128]=pair_ratio(a*r[at]/v,a*a/(2*v),fixed).sum(1)
    return int(scores.argmax())


def finite():
    rng=np.random.default_rng(8371)
    for j in range(80):
        z=rng.normal(size=8);a=rng.uniform(.05,.3,size=8);c=rng.uniform(.05,.4,size=8);v=rng.uniform(.2,.8)
        f=np.arange(8)==2;fix2=np.arange(8)==7;mask=rng.choice([True,False],8)
        ranked,logits=tag_terms(z,a,v,f,mask,c,fix2)
        for i in range(8):
            atoms=[0.] if not mask[i] else [2*c[i]] if fix2[i] else [-2*c[i],0.,0.,2*c[i]]
            law=lambda t:np.mean(np.exp(-(t-np.array(atoms))**2/(2*v)))
            A=law(z[i]-a[i]);B=law(z[i]+a[i]);Z=law(z[i])
            np.testing.assert_allclose([ranked[i],logits[i]],[np.log((A if f[i] else (A+B)/2)/Z),np.log(A/B)],atol=1e-13)
    print('640 exact four-sign nuisance and target checks')


def run(seed):
    base,_,_=frame(seed);m=base.model;v=base.noise_var;rng=np.random.default_rng([994521,seed])
    p,q=rng.choice(m.p,2,replace=False);u=[integer(z) for z in rng.integers(2,size=(3,m.b),dtype=np.uint8)]
    ids=[(int(j)<<m.b)|k for j,k in zip((p,p,q),u,strict=True)];y=rng.normal(0,np.sqrt(v),m.n)
    for w in ids:
        i,x=m.symbols(w);y[m.positions[i]]+=x
    s=PolarScenario(m,y,3,v);t=time.perf_counter();tag=collision_placement(s,y,3);common=time.perf_counter()-t
    arms={}
    keys=['mixture','gaussian','magnitude'];keys=keys[seed%3:]+keys[:seed%3]
    for kind in keys:
        t=time.perf_counter();index,found=singleton(s,y,tag,3,kind)
        arms[kind]=dict(q=index,ids=found,correct=bool(found and found[0]==ids[2]),
                        wrong=bool(found and found[0] not in ids),seconds=time.perf_counter()-t+common)
    return dict(seed=seed,true_ids=ids,tag=tag,p=int(p),q=int(q),arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['finite','conditional']);a=p.parse_args()
    if a.task=='finite':finite()
    else:
        out=OUT/'triple';out.mkdir(exist_ok=True)
        for seed in range(995001,995025):
            write(out/f'{seed}.json',run(seed));print(seed,flush=True)
