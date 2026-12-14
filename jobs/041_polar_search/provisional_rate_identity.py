"""Finite legal-competitor odds and low-order dual dependencies of the original payload generator."""

from collections import Counter
from itertools import combinations
import json
import math

import numpy as np

from provisional import PolarCode
from framework.polar_tractable import bits,integer


def dual_counts(code):
    keys=[integer(col) for col in code.encode(np.eye(code.payload_bits,dtype=np.uint8)).T]
    kept={i:k for i,k in enumerate(keys) if k}
    if len(set(kept.values()))!=len(kept):
        raise ValueError('Pair-count formulas here require distinct nonconstant generator columns')
    inv={k:i for i,k in kept.items()}
    pairs=Counter(); triples=[]
    for (i,a),(j,b) in combinations(kept.items(),2):
        key=a^b;pairs[key]+=1
        if inv.get(key,-1)>j:triples.append((i,j,inv[key]))
    total=sum(v*(v-1)//2 for v in pairs.values())
    assert total%3==0
    return dict(nonconstant=len(kept),zero=code.n-len(kept),triples=triples,weight_four=total//3)


def small():
    rng=np.random.default_rng(411001)
    checked=0
    for b,n,crc in ((3,8,4),(5,16,8)):
        code=PolarCode(b,n,crc)
        messages=np.stack([bits(i,b) for i in range(1<<b)])
        waves=code.encode(messages)
        generator=code.encode(np.eye(b,dtype=np.uint8))
        J=np.flatnonzero(generator.any(axis=0))
        signs=1.-2*waves[:,J]
        # Direct dual enumeration includes all supports, including repeated columns at small dimensions.
        masks=np.stack([bits(i,len(J)) for i in range(1<<len(J))])
        dual=masks[np.all((masks@generator[:,J].T)%2==0,axis=1)]
        for _ in range(15):
            t=rng.uniform(-.55,.55,len(J))
            logcosh=np.logaddexp(t,-t)-math.log(2.)
            D=np.where(dual.astype(bool),np.tanh(t),1.).prod(axis=1).sum()
            logweights=signs@t
            for w in (0,len(waves)//2,len(waves)-1):
                S=logweights[w]-logcosh.sum()
                exact=np.exp(np.delete(logweights,w)-logweights[w]).sum()
                np.testing.assert_allclose((1<<b)*math.exp(-S)*D-1,exact,rtol=2e-12,atol=2e-12)
                checked+=1
    return checked


if __name__=='__main__':
    print(json.dumps(dict(exact=small(),actual=dual_counts(PolarCode(87,512,16))),indent=2))
