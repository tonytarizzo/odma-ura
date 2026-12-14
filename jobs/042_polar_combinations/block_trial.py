"""Exact whole-block enumeration and prospectively paired occupied-word challenge."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

from innovation_dual import CountBank,PolarCode,query
from innovation_trial import OUT,PANELS,measure,reconstruct,write
from block_join import BlockProjection,plan,select


def span(rows):
    result=[0];seen={0}
    for r in rows:
        if r not in seen:
            step=[x^r for x in result];result+=step;seen.update(step)
    return result


def check():
    rng=np.random.default_rng(42171);G=np.zeros((8,3,4),np.uint8)
    for j in range(3):
        for lane in range(2):G[2+2*j+lane,lane,[j,3]]=1
    for j in range(4):G[j%2,2,j]=1
    G=G.reshape(8,12);p=BlockProjection(G,2,3);assert p.dimension==8
    binary=(np.arange(1,256)[:,None]>>np.arange(8))&1;words=(binary@G)%2
    fields=rng.normal(size=(8,3,4))
    exact=logsumexp(-fields.reshape(8,12)@words.T,axis=1)
    np.testing.assert_allclose(p.relative(fields),exact,atol=1e-12)
    np.testing.assert_allclose(p.relative(fields,direct=True),exact,atol=1e-12)
    examples=0
    for b in (87,88):
        p=plan(b);assert p.dimension==b+84
        code=PolarCode(b,512,16,128);G=code.encode(np.eye(b,dtype=np.uint8)).reshape(b,8,64)
        f=rng.normal(size=(2,8,64));observed=[]
        np.testing.assert_allclose(p.relative(f,observe=observed),p.relative(f,direct=True),atol=1e-10)
        np.testing.assert_allclose(p.relative(f*0),np.log(float((1<<p.dimension)-1)),atol=1e-11)
        for group,(chars,values,nz) in enumerate(observed):
            js=[group+16*i for i in range(4)]
            mat=G[:,:,js].reshape(b,32);packed=[int.from_bytes(x.tobytes(),'big') for x in np.packbits(mat,axis=1)]
            suffix=np.array(span(packed[p.early:]),dtype=np.uint32)
            basis=[int(chars[1<<i]) for i in range(len(chars).bit_length()-1)]
            for z in (0,13,381,1829):
                phase=0
                for i in range(p.early):
                    if (z>>i)&1:phase^=packed[i]
                patterns=suffix^phase;words=((patterns[:,None]>>np.arange(31,-1,-1,dtype=np.uint32))&1)
                scores=-f[:,:,js].reshape(2,32)@words.T
                loc=sum(((z&k).bit_count()%2)<<i for i,k in enumerate(basis))
                np.testing.assert_allclose(values[:,loc],logsumexp(scores,axis=1),atol=1e-12)
                if z==0:np.testing.assert_allclose(nz,logsumexp(scores[:,patterns!=0],axis=1),atol=1e-12)
                examples+=2
    print('8 exhaustive nonzero partitions; 2 dense global checks; 2 flat normalizations;',examples,'physical local partitions')


def case(seed,panel):
    s,truth,m,base,c=reconstruct(seed,panel);ref=OUT/f'join_{panel}'/f'frame_{seed}.json'
    prior=json.loads(ref.read_bytes());fit=Counter(dict(m['cancellation_action']));bank=CountBank(s,m['bank'])
    t=time.perf_counter()
    if fit:
        r=s.y-bank.matrix@bank.vector(fit);w,score=select(s,bank,fit,r);q=(s.model.split(w)[0],w)
        code=PolarCode(s.model.b,512,16,4096);out,words,trace=query(s,bank.words,fit,r,code,q)
        metric=measure(out,words,truth);metric.pop('action');llr=trace['llr']
    else:
        w=score=llr=None;metric=prior['base']
    elapsed=time.perf_counter()-t
    return dict(seed=seed,ref=hashlib.sha256(ref.read_bytes()).hexdigest(),arms={a:prior['arms'][a] for a in ('rate','join','join_gate')},
                block=metric,word=w,score=score,llr=llr,seconds=elapsed,costs=c,prior_seconds=prior['seconds'])


if __name__=='__main__':
    what=sys.argv[1]
    if what=='check':check()
    else:
        directory=OUT/f'block_{what}';directory.mkdir(exist_ok=True)
        for seed in PANELS[what]:
            path=directory/f'frame_{seed}.json'
            if not path.exists():write(path,case(seed,what));print(seed,flush=True)
