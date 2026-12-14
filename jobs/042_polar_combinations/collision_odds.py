"""Certified upper bound on co-placement odds in a product-chip two-user model."""
from itertools import combinations,product
import sys
import time

import numpy as np
from scipy.special import logsumexp

from frames import OUT,frame,read,write
from collision import pair_ratio
from framework.polar_tractable import integer


def one(a,r,v,fixed):
    h=a*r/v
    return np.where(fixed,h,np.logaddexp(h,-h)-np.log(2.))-a*a/(2*v)


def overlap(a,b,r,v,f,g):
    terms=[]
    for x,y in product((-1,1),repeat=2):
        amp=x*a+y*b
        allowed=((x==1)|~f)&((y==1)|~g)
        terms.append(np.where(allowed,(amp*r-.5*amp**2)/v,-np.inf))
    return logsumexp(terms,axis=0)-((~f).astype(int)+(~g).astype(int))*np.log(2.)


def evidence(positions,amplitudes,fixed,r,v,k=16):
    P=len(positions);single=np.empty(P);same=np.empty(P)
    for start in range(0,P,128):
        stop=min(start+128,P);at=positions[start:stop];a=amplitudes[start:stop];obs=r[at]
        single[start:stop]=one(a,obs,v,fixed).sum(axis=1)
        same[start:stop]=pair_ratio(a*obs/v,a*a/(2*v),fixed).sum(axis=1)
    top=np.argsort(-single,kind='stable')[:k];distinct=[]
    for p,q in combinations(top,2):
        at,i,j=np.intersect1d(positions[p],positions[q],assume_unique=True,return_indices=True)
        a,b=amplitudes[p,i],amplitudes[q,j];f,g=fixed[i],fixed[j]
        adj=overlap(a,b,r[at],v,f,g)-one(a,r[at],v,f)-one(b,r[at],v,g)
        distinct.append(single[p]+single[q]+adj.sum())
    odds=logsumexp(same)-np.log(2.)-logsumexp(distinct)
    best=same.max()-np.log(2.)-max(distinct)
    return dict(bound=float(odds),max_pair=float(best),placement=int(same.argmax()))


def finite():
    rng=np.random.default_rng(426004);count=0
    for t in range(20):
        P=4;n=6;d=3;pos=np.stack([rng.choice(n,d,replace=False) for _ in range(P)])
        amp=rng.uniform(.1,1.,(P,d));const=np.array([False,False,t%2==0]);r=rng.normal(size=n);v=.8
        wave=[]
        for p in range(P):
            words=[]
            for signs in product((-1,1),repeat=d-sum(const)):
                x=np.ones(d);x[~const]=signs;z=np.zeros(n);z[pos[p]]=x*amp[p];words.append(z)
            wave.append(np.stack(words))
        llr=lambda z:logsumexp((z@r-.5*(z*z).sum(axis=-1))/v)-np.log(len(z))
        pair=lambda p,q:llr((wave[p][:,None]+wave[q][None,:]).reshape(-1,n))
        expected=logsumexp([pair(p,p) for p in range(P)])-np.log(2.)-logsumexp([pair(p,q) for p,q in combinations(range(P),2)])
        full=evidence(pos,amp,const,r,v,4);restrict=evidence(pos,amp,const,r,v,2)
        np.testing.assert_allclose(full['bound'],expected,atol=1e-12);assert restrict['bound']>=expected-1e-12;count+=1
    print(count,'exact overlapping two-user odds and restricted positive-sum bounds')


def run(seed):
    ref,_,g=frame(seed);m=ref.model;rng=np.random.default_rng([741228,seed]);p,q=map(int,rng.choice(m.p,2,replace=False))
    u=[integer(v) for v in rng.integers(2,size=(2,m.b),dtype=np.uint8)]
    noise=rng.normal(0,np.sqrt(ref.noise_var),m.n);old=read(OUT/'pair_population'/f'{seed}.json');data={}
    for name,sp in [('same',p),('distinct',q)]:
        labels=[p<<m.b|u[0],sp<<m.b|u[1]];y=noise.copy()
        for w in labels:
            at,x=m.symbols(w);y[m.positions[at]]+=x
        t=time.perf_counter();o=evidence(m.positions,m.amplitudes,np.asarray(m.keys,dtype=object)==0,y,ref.noise_var)
        data[name]=dict(**o,seconds=time.perf_counter()-t,reference=old['rows'][name])
    return dict(seed=seed,rows=data)


if __name__=='__main__':
    if sys.argv[1]=='finite':finite()
    else:
        root=OUT/'collision_odds';root.mkdir(exist_ok=True)
        for seed in range(996001,996041):
            write(root/f'{seed}.json',run(seed));print(seed,flush=True)
