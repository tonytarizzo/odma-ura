"""Two bounded error dictionaries joined on the syndrome of a reliable physical projection."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/040_polar_repair')]
from baselines.polar import append_crc
from framework.polar_local_syndrome import selected_image,syndrome
from legal_hull_scl import equations


def parameterize(code,rules):
    free=[i for i in range(code.k) if i not in rules]
    words=np.zeros((len(free)+1,code.k),np.uint8)
    words[1:,free]=np.eye(len(free),dtype=np.uint8)
    for i in sorted(rules):
        lhs,rhs=rules[i]
        words[:,i]=np.bitwise_xor.reduce(words[:,lhs],axis=1,initial=np.uint8(rhs))
    payload=words[:,:code.payload_bits]
    if not np.array_equal(words,append_crc(payload,code.crc_bits)):
        raise ValueError('Invalid parameterization of CRC intersection')
    return payload[0],payload[1:]^payload[0]


def projected(code,anchor,basis,llr,checks):
    # Group key bit i is the coefficient of the i-th free variable; store physical offsets separately.
    ca=code.encode(anchor)
    gen=code.encode(basis) if len(basis) else np.empty((0,code.n),np.uint8)
    packed=np.packbits(gen.T,axis=1,bitorder='little')
    by_key={}
    for j,b in enumerate(packed):
        key=int.from_bytes(b.tobytes(),'little')
        by_key[key]=by_key.get(key,0.)+float(llr[j])*(1-2*int(ca[j]))
    constant=by_key.pop(0,0.)
    keys=sorted(by_key)
    fields=np.array([by_key[k] for k in keys])
    r=len(basis)
    if not r:
        return dict(keys=[],fields=fields,constant=constant,sel=np.empty(0,int),columns=np.empty(0,np.uint32),
                    inv=np.empty((0,0),np.uint8),sides=(np.empty(0,int),np.empty(0,int)))
    sel,columns,inv=selected_image(keys,abs(fields),r,min(checks,len(keys)-r))
    ordered=sorted(range(len(sel)),key=lambda j:(-abs(fields[sel[j]]),keys[sel[j]]))
    return dict(keys=keys,fields=fields,constant=constant,sel=sel,columns=columns,inv=inv,
                sides=(np.array(ordered[::2],int),np.array(ordered[1::2],int)))


@lru_cache(maxsize=128)
def partial_indices(length,radius):
    # One sentinel for fewer-than-radius error patterns; a repeated sentinel changes no actual coordinate.
    return np.array([t+(length,)*(radius-len(t)) for n in range(min(radius,length)+1)
                     for t in combinations(range(length),n)],np.int16).reshape(-1,radius)


def joined(proj,radius,cap):
    columns,sel,sides=proj['columns'],proj['sel'],proj['sides']
    hard=(proj['fields'][sel]<0).astype(np.uint8)
    target=syndrome(columns,hard)
    groups=[]
    for side in sides:
        local=partial_indices(len(side),radius)
        where=np.r_[side,len(columns)][local]
        synd=np.bitwise_xor.reduce(np.r_[columns,np.uint32(0)][where],axis=1)
        groups.append((where,synd))
    (left,lcode),(right,rcode)=groups
    order=np.argsort(rcode,kind='stable')
    lo=np.searchsorted(rcode[order],lcode^target)
    hi=np.searchsorted(rcode[order],lcode^target,side='right')
    sizes=hi-lo; count=int(sizes.sum())
    meta=dict(partial=[len(left),len(right)],join_count=count,cap_exceeded=count>cap)
    if count>cap or not count:
        return np.empty((0,proj['inv'].shape[0]),np.uint8),meta
    which=np.repeat(np.arange(len(left)),sizes)
    offsets=np.arange(count)-np.repeat(np.cumsum(sizes)-sizes,sizes)
    other=order[lo[which]+offsets]
    values=np.tile(np.r_[hard,np.uint8(0)],(count,1))
    idx=np.arange(count)[:,None]
    values[idx,left[which]]^=1
    values[idx,right[other]]^=1
    r=proj['inv'].shape[0]
    return (values[:,:r]@proj['inv'])&1,meta


def search(code,llr,paths=None,checks=24,radius=3,cap=131072):
    tick=time.perf_counter()
    rules=equations(code,paths)
    if rules is None:
        return np.empty((0,code.payload_bits),np.uint8),np.array([]),dict(empty_section=True,seconds=time.perf_counter()-tick)
    anchor,base=parameterize(code,rules)
    proj=projected(code,anchor,base,llr,checks)
    t0=time.perf_counter()
    z,meta=joined(proj,radius,cap)
    t1=time.perf_counter()
    payload=((z@base)&1)^anchor
    # Full original code re-encoding and signed scoring, in chunks to bound work space.
    scores=np.empty(len(payload))
    for i in range(0,len(payload),512):
        x=code.encode(payload[i:i+512])
        scores[i:i+512]=.5*np.einsum('ij,j->i',1.-2.*x,llr,optimize=False)
    meta.update(empty_section=False,dimension=len(base),physical_characters=len(proj['keys']),build_seconds=t0-tick,
                join_seconds=t1-t0,score_seconds=time.perf_counter()-t1,seconds=time.perf_counter()-tick)
    return payload,scores,meta
