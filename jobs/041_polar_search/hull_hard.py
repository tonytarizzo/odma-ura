"""Exact hard-output conditioning in the original polar recursion, with causal affine pivots."""

from collections import Counter
import itertools
import time
import numpy as np
from scipy.special import logsumexp

from hull_chip import ChipRows
from hull_search import feasible
from baselines.polar import PolarCode,append_crc
from framework.polar_tractable import integer


def conditioned_scl(code,llr,rules,pos,values,width):
    pos=np.asarray(pos,dtype=int);bits=np.asarray(values,dtype=np.uint8)
    if len(pos)!=len(bits) or len(set(pos))!=len(pos) or np.any(bits>1):
        raise ValueError('Expected distinct hard output coordinates with binary signs')
    if rules is None:
        return np.empty((0,code.payload_bits),np.uint8),np.empty(0),{}
    lp0=-np.logaddexp(0.,-llr);lp1=-np.logaddexp(0.,llr)
    correction=-np.where(bits,lp1[pos],lp0[pos]).sum()
    lp0[pos]=np.where(bits,-np.inf,0.);lp1[pos]=np.where(bits,0.,-np.inf)
    index=np.full(code.n,-1,dtype=int);index[code.information]=np.arange(code.k)
    stats=Counter()

    def node(z,o,cost,history,start):
        length=z.shape[1]
        if not length==1:
            half=length//2
            a0,b0=z[:,:half],z[:,half:];a1,b1=o[:,:half],o[:,half:]
            f0=np.logaddexp(a0+b0,a1+b1);f1=np.logaddexp(a0+b1,a1+b0)
            left,metric,old,h=node(f0,f1,cost,history,start)
            zero=b0[old]+np.where(left!=0,a1[old],a0[old])
            one=b1[old]+np.where(left!=0,a0[old],a1[old])
            denom=np.logaddexp(zero,one)
            if np.any(np.isneginf(denom)):
                raise ArithmeticError('Selected an impossible complete left-child word')
            right,end,origin,h=node(zero-denom,one-denom,metric,h,start+half)
            return np.c_[left[origin]^right,right],end,old[origin],h
        j=index[start]
        if j<0 or j in rules:
            if j<0:
                forced=np.zeros(len(cost),np.uint8)
            else:
                cols,rhs=rules[j]
                forced=np.bitwise_xor.reduce(history[:,cols],axis=1,initial=np.uint8(rhs))
                history[:,j]=forced
            next_cost=cost-np.where(forced,o[:,0],z[:,0])
            idx=np.flatnonzero(np.isfinite(next_cost))
            stats['impossible_children']+=len(cost)-len(idx)
            return forced[idx,None],next_cost[idx],idx,history[idx]
        both=cost[:,None]-np.c_[z[:,0],o[:,0]]
        allowed=int(np.isfinite(both).sum())
        idx=np.argsort(both.ravel(),kind='stable')[:min(width,allowed)]
        origin=idx//2
        bit=(idx%2).astype(np.uint8)
        h=history[origin].copy();h[:,j]=bit
        stats['finite_children']+=allowed;stats['impossible_children']+=both.size-allowed
        return bit[:,None],both.ravel()[idx],origin,h

    enc,metric,_,data=node(lp0[None],lp1[None],np.zeros(1),np.zeros((1,code.k),np.uint8),0)
    if not len(data):
        return np.empty((0,code.payload_bits),np.uint8),np.empty(0),dict(stats)
    payload=data[:,:code.payload_bits]
    if not np.array_equal(code.encode(payload),enc) or np.any(enc[:,pos]!=bits):
        raise RuntimeError('Physical or CRC support lost on hard-conditioned paths')
    result=metric+correction
    expected=np.logaddexp(0.,-(1.-2.*enc)*llr).sum(axis=1)
    np.testing.assert_allclose(result,expected,atol=5e-10,rtol=0)
    order=np.argsort(result,kind='stable')
    return payload[order],result[order],dict(stats)


def query(s,p,llr,mats,indices,values):
    tic=time.perf_counter()
    rules=mats.rules(np.array(indices,dtype=int),np.array(values,np.uint8))
    setup=time.perf_counter()-tic
    tic=time.perf_counter()
    bits,_,stats=conditioned_scl(s.model.code,llr,rules,indices,values,128)
    work=time.perf_counter()-tic
    tic=time.perf_counter()
    ids=[s.model.word(p,v) for v in bits]
    score=None;choice=[]
    if len(ids):
        field=.5*np.einsum('ij,j->i',1.-2.*s.model.code.encode(bits),llr)
        amp=s.model.amplitudes[p];winner=int(np.argmax(field))
        score=float(field[winner]-amp@amp/(2*s.noise_var)-s.model.B*np.log(2.))
        if score>0:
            choice=[ids[winner]]
    return dict(ids=ids,best=score,selected=choice,stats=stats,setup_seconds=setup,beam_seconds=work,
                scoring_seconds=time.perf_counter()-tic)


def finite():
    code=PolarCode(4,16,8,16);mat=ChipRows(code)
    rng=np.random.default_rng(802810)
    words=np.array(list(itertools.product((0,1),repeat=4)),np.uint8);enc=code.encode(words)
    tests=0
    for i in range(90):
        n=i%17;j=np.sort(rng.choice(16,n,replace=False))
        pat=enc[rng.integers(16),j].copy() if i%3 else rng.integers(2,size=n,dtype=np.uint8)
        rules=mat.rules(j,pat);llr=rng.normal(size=16)
        payload,score,stats=conditioned_scl(code,llr,rules,j,pat,16)
        truth=np.flatnonzero((enc[:,j]==pat).all(axis=1))
        expected=np.logaddexp(0.,-(1.-2.*enc)*llr).sum(axis=1)
        order=truth[np.argsort(expected[truth],kind='stable')]
        assert [integer(x) for x in payload]==list(order) and len(order)==(0 if rules is None else 1<<(12-len(rules)))
        np.testing.assert_allclose(score,expected[order],rtol=0,atol=1e-12)
        tests+=1
    return tests
