"""Direct sector and exhaustive-generator validation before transferring to the K50 configuration."""
import argparse
from collections import Counter
from itertools import product
import sys
import time
import numpy as np
from scipy.special import logsumexp

from frames import OUT,ROOT,counts,read,write,frame
from framework.polar_sector_challenge import ColumnProjection,projection,select
from framework.polar_constituent_challenge import _select as specialized
from framework.polar_full_pattern import CountBank


def finite():
    rng=np.random.default_rng(4775);tested=0
    for n,b,e,lanes in [(8,4,2,4),(8,5,3,4),(6,4,2,3),(8,4,3,4)]:
        for trial in range(4):
            G=rng.integers(2,size=(b,n),dtype=np.uint8)
            if trial==0:G[0]=G[-1]
            plan=ColumnProjection(G,e,lanes);width=n//lanes
            early=np.array(list(product((0,1),repeat=e)),np.uint8)@G[:e]%2
            later=np.array(list(product((0,1),repeat=b-e)),np.uint8)@G[e:]%2
            pieces=[np.unique(later.reshape(-1,lanes,width)[:,:,j],axis=0) for j in range(width)]
            code={tuple((u^np.array(y,dtype=np.uint8).T.ravel()).tolist()) for u in early for y in product(*pieces)}
            assert len(code)==1<<plan.dimension
            code.remove((0,)*n);matrix=np.array(list(code))
            fields=rng.normal(size=(7,n))
            direct=logsumexp(-fields@matrix.T,axis=1)
            for brute in (False,True):
                np.testing.assert_allclose(plan.relative(fields.reshape(7,lanes,width),direct=brute),direct,rtol=3e-12,atol=3e-12);tested+=7
    for b in (87,88):
        c,p=projection(b,512,16);field=rng.normal(size=(3,8,64))
        np.testing.assert_allclose(p.relative(field),p.relative(field,direct=True),rtol=1e-11,atol=1e-10)
        print(b,'kept prefix bits',p.early,'effective sectors',p.rank,'supercode dimension',p.dimension)
    print(tested,'exhaustive nonzero supercode partition comparisons')


def audit(seed):
    s,truth,_=frame(seed);d=read(OUT/'development'/f'prefix_{seed}.json')['prefix']['held']
    fit=Counter(dict(d['cancellation_action']));bank=CountBank(s,d['bank']);r=s.y-bank.matrix@bank.vector(fit)
    times={};values={}
    for k,fn in ((('generic',select),('specialized',specialized)) if seed%2 else (('specialized',specialized),('generic',select))):
        t=time.perf_counter();w,x=fn(s,bank,fit,r);times[k]=time.perf_counter()-t;values[k]=(w,x)
    assert values['generic'][0]==values['specialized'][0]
    np.testing.assert_allclose(values['generic'][1],values['specialized'][1],rtol=1e-10,atol=2e-9)
    return dict(seed=seed,values=values,seconds=times)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['finite','audit']);a=p.parse_args()
    if a.task=='finite':finite()
    else:
        out=OUT/'sector';out.mkdir(exist_ok=True)
        for seed in range(973001,973013):
            write(out/f'{seed}.json',audit(seed));print(seed,flush=True)
