"""Exact absorption and CRC checks for binary translations of the physical code-coordinate indices."""
from collections import Counter, defaultdict
import json
import math

import numpy as np
from guide import PolarCode, append_crc, polar_transform


def exact_survivors(u, weights, frozen, width):
    active = {()}
    for t in range(len(frozen)):
        bins = defaultdict(int)
        for bits,weight in zip(u,weights,strict=True):
            child = tuple(bits[:t+1])
            if child[:-1] in active and (not frozen[t] or child[-1]==0):
                bins[child] += weight
        ranked = sorted(bins,key=bins.get,reverse=True)
        if len(ranked)>width:
            assert bins[ranked[width-1]]>bins[ranked[width]]
        active = set(ranked[:width])
    return active


def small():
    n=8
    code=PolarCode(2,n,4,8)
    u=((np.arange(2**n)[:,None]>>np.arange(n-1,-1,-1))&1).astype(np.uint8)
    x=polar_transform(u)
    num=np.array([2,3,7,11,13,17,19,31])
    den=np.array([7,11,5,13,2,29,31,3])
    def weights(c):
        return [math.prod(map(int,z)) for z in np.where(c,num,den)]
    checks=0
    for t in range(n):
        p=np.arange(n)^t
        trans=polar_transform(x[:,p])
        for w in (1,2,3,4,7):
            original=exact_survivors(u,weights(x),code.frozen,w)
            moved=exact_survivors(trans,weights(x),code.frozen,w)
            assert moved=={tuple(v) for old,v in zip(u,trans,strict=True) if tuple(old) in original}
            checks+=1
    return checks


def rank(rows):
    basis={}
    for row in rows:
        value=int.from_bytes(np.packbits(row).tobytes(),'big')
        while value and value.bit_length() in basis:
            value ^= basis[value.bit_length()]
        if value:
            basis[value.bit_length()]=value
    return len(basis)


def large():
    code=PolarCode(87,512,16,128)
    gen=code.encode(np.eye(87,dtype=np.uint8))
    index=np.arange(512)
    histogram=Counter()
    # Frozen set downward closure under each component of binary domination.
    for j in range(9):
        upper=index[(index&(1<<j)!=0)&code.frozen]
        assert code.frozen[upper^(1<<j)].all()
    for offset in range(512):
        inputs=polar_transform(gen[:,index^offset])
        assert not inputs[:,code.frozen].any()
        data=inputs[:,code.information]
        residual=append_crc(data[:,:87],16)[:,87:]^data[:,87:]
        histogram[rank(residual)]+=1
    return dict(sorted(histogram.items()))


if __name__=='__main__':
    print(json.dumps(dict(exhaustive_beams=small(),naive_crc_syndrome_rank_by_offset=large()),indent=2))
