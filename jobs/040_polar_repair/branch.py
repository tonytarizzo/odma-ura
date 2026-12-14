"""Pair-wise list cuts and one failed-trunk restart on matched physical SCL inputs."""
import itertools
import json
from pathlib import Path
import sys
import time
import hashlib

import numpy as np
from scipy.special import logsumexp
from frozen_run import PolarCode, append_crc, integer, panel, polar_transform


def search(code,x,mode,fixed=()):
    n,L=code.n,code.list_size
    prescribed=dict(zip(code.information[:len(fixed)],fixed,strict=True))
    pair_ends=set((code.information[2::2]-1).tolist()+[n-1])
    def visit(alpha,pm,i):
        m=alpha.shape[1]
        if m==1:
            if code.frozen[i] or i in prescribed:
                bits=np.full(len(pm),prescribed.get(i,0),np.uint8)
                origin=np.arange(len(pm))
            else:
                bits=np.tile(np.array([0,1],dtype=np.uint8),len(pm))
                origin=np.repeat(np.arange(len(pm)),2)
            score=pm[origin]+np.logaddexp(0.,-(1.-2.*bits)*alpha[origin,0])
            if (mode=='pairs' and i in pair_ends) or (mode!='pairs' and not code.frozen[i]):
                keep=np.argsort(score,kind='stable')[:L]
                score,bits,origin=score[keep],bits[keep],origin[keep]
            return bits[:,None],bits[:,None],score,origin
        h=m//2;a,b=alpha[:,:h],alpha[:,h:]
        left,u,pm,org=visit(np.logaddexp(0,a+b)-np.logaddexp(a,b),pm,i)
        right,v,pm,k=visit(b[org]+(1.-2.*left)*a[org],pm,i+h)
        return np.concatenate([left[k]^right,right],1),np.concatenate([u[k],v],1),pm,org[k]
    _,u,pm,_=visit(x[None,:],np.zeros(1),0)
    d=u[:,code.information];valid=np.flatnonzero((append_crc(d[:,:code.payload_bits],code.crc_bits)==d).all(axis=1))
    valid=valid[np.argsort(pm[valid],kind='stable')]
    return d,pm,d[valid,:code.payload_bits]


def sibling(code,x,leaves):
    # Compute each SC bit-channel LLR on the fixed leading path in one traversal.
    chosen=leaves[0];u=np.zeros(code.n,np.uint8);u[code.information]=chosen
    fields=np.empty(code.n)
    def visit(alpha,i):
        if len(alpha)==1:
            fields[i]=alpha[0]
            return u[i:i+1]
        a,b=np.split(alpha,2);left=visit(np.logaddexp(0,a+b)-np.logaddexp(a,b),i)
        right=visit(b+(1.-2.*left)*a,i+len(a))
        return np.concatenate((left^right,right))
    visit(x,0)
    disagreement=np.flatnonzero((leaves[:,:code.payload_bits]!=chosen[:code.payload_bits]).any(axis=0))
    length=int(disagreement[0]) if len(disagreement) else code.payload_bits
    if not length:return (),0
    cut=int(np.argmin((1.-2.*chosen[:length])*fields[code.information[:length]]))
    return tuple(map(int,chosen[:cut]))+(1-int(chosen[cut]),),length


def finite():
    rng=np.random.default_rng(954)
    checked=0
    for bits,crc,n in [(3,0,8),(2,4,8),(3,4,8)]:
        source=np.array(list(itertools.product(range(2),repeat=n)),np.uint8)
        signs=1.-2.*polar_transform(source)
        for L in (1,2,4):
            c=PolarCode(bits,n,crc,L)
            for _ in range(5):
                x=rng.normal(size=n);lw=-np.logaddexp(0,-signs*x).sum(1)
                for mode,fixed in [('pairs',()),('restart',(1,0))]:
                    prefixes=[()]; forced=dict(zip(c.information[:len(fixed)],fixed))
                    for i in range(n):
                        opts=(forced.get(i,0),) if i in forced or c.frozen[i] else (0,1)
                        prefixes=[p+(v,) for p in prefixes for v in opts]
                        if (i==n-1 or i+1 in c.information[2::2]) if mode=='pairs' else not c.frozen[i]:
                            prefixes.sort(key=lambda p:logsumexp(lw[(source[:,:len(p)]==p).all(axis=1)]),reverse=True)
                            prefixes=prefixes[:L]
                    d,pm,_=search(c,x,mode,fixed)
                    np.testing.assert_array_equal(d,np.array(prefixes)[:,c.information])
                    uu=np.zeros((len(d),n),np.uint8);uu[:,c.information]=d
                    np.testing.assert_allclose(pm,np.logaddexp(0,-(1.-2.*polar_transform(uu))*x).sum(1),atol=1e-12)
                    checked+=1
                d,_,w=search(c,x,'ordinary')
                np.testing.assert_array_equal(c.decode_list(x)[0],w)
                fixed,size=sibling(c,x,d)
                if size:
                    assert not (d[:,:len(fixed)]==fixed).all(axis=1).any()
    return checked


def evaluate(name,c,wide):
    observations=[]; times=dict(ordinary=0.,pairs=0.,restart_extra=0.,wide=0.)
    for seed,x,h,pats,truth,bank,ref in panel(name):
        assert hashlib.sha256(x.tobytes()).hexdigest()==h
        begin=time.perf_counter();d,_,words=search(c,x,'ordinary');base=list(map(integer,words));times['ordinary']+=time.perf_counter()-begin
        assert base==ref['ordinary128']
        begin=time.perf_counter();_,_,words=search(c,x,'pairs');pairs=list(map(integer,words));times['pairs']+=time.perf_counter()-begin
        begin=time.perf_counter();fixed=();length=None;altern=[]
        if not base:
            fixed,length=sibling(c,x,d)
            if fixed:altern=list(map(integer,search(c,x,'restart',fixed)[2]))
        times['restart_extra']+=time.perf_counter()-begin
        begin=time.perf_counter();w256=list(map(integer,wide.decode_list(x)[0]));times['wide']+=time.perf_counter()-begin
        candidate=dict(ordinary=base,pairs=pairs,restart=base+altern,wide=w256,wide512=ref['ordinary512'])
        relevant=[w for w in truth if (w>>87) in pats]
        accessible=[w for w in relevant if fixed and ((w%(1<<87))>>(87-len(fixed)))==integer(fixed)]
        observations.append(dict(seed=seed,h=h,patterns=sorted(pats),truth=relevant,bank_on_pattern=[w for w in bank if (w>>87) in pats],
            ids=candidate,common_prefix=length,flipped=len(fixed) if fixed else None,accessible=accessible))
    return dict(times=times,rows=observations)


if __name__=='__main__':
    folder=Path(sys.argv[1]);folder.mkdir(parents=True,exist_ok=False)
    checked=finite();print('exhaustive checks',checked,flush=True)
    for name in ('supplied','paid'):
        data=evaluate(name,PolarCode(87,512,16,128),PolarCode(87,512,16,256))
        (folder/(name+'.json')).write_text(json.dumps(dict(**data,checks=checked,design=hashlib.sha256(
            Path(__file__).with_name('branch_design.md').read_bytes()).hexdigest()),separators=(',',':')))
        print(name,len(data['rows']),flush=True)
