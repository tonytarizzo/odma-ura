"""A single bounded polar SCL beam over a finite cover of affine chip-error cosets."""

from collections import Counter
import itertools
import math
import time
import numpy as np
from scipy.special import logsumexp

from hull_chip import ChipRows,LOG_MAJORITY,independent_rows
from hull_search import equations,eliminate,constrained
from baselines.polar import PolarCode,append_crc
from framework.polar_tractable import integer


def extend_patterns(old,field,i,limit):
    return sorted(old+[(cost+field,mask|(1<<i)) for cost,mask in old])[:limit]


def cover(mats,llr,limit):
    rows={};selected=[];patterns=[(0.,0)]
    baseline=0.
    for j in np.argsort(-np.abs(llr),kind='stable'):
        x=mats.keys[j]
        while x and x.bit_length() in rows:
            x^=rows[x.bit_length()]
        if not x:
            continue
        w=abs(float(llr[j]))
        candidate=extend_patterns(patterns,w,len(selected),limit)
        shift=baseline+float(np.logaddexp(0.,-w))
        logmass=logsumexp([-c for c,_ in candidate])-shift
        if logmass < -LOG_MAJORITY:
            break
        selected.append(int(j));rows[x.bit_length()]=x
        patterns=candidate;baseline=shift
    return np.array(selected,dtype=int),[int(m) for _,m in patterns],float(math.exp(logsumexp([-c for c,_ in patterns])-baseline))


def fixed_weight(m,limit):
    patterns=[(0.,0)]
    for j in range(m):
        patterns=extend_patterns(patterns,1.,j,limit)
    return [int(mask) for _,mask in patterns]


def coset_rules(mats,selected,hard,masks):
    if len(masks)!=len(set(masks)) or any(not 0<=e<1<<len(hard) for e in masks):
        raise ValueError('Require distinct errors on the chosen chips')
    n=mats.code.k
    # The CRC and chosen chip rows have independent restrictions by construction.
    Q=np.vstack((mats.crc[:,:n],mats.generator[selected]))
    marks=np.array([[(e>>j)&1 for e in masks] for j in range(len(selected))],np.uint8).reshape(len(selected),len(masks))
    rhs=np.vstack((np.zeros((mats.code.crc_bits,len(masks)),np.uint8),hard[:,None]^marks))
    reduced,piv=eliminate(np.c_[Q,rhs],range(n-1,-1,-1))
    if len(piv)!=Q.shape[0]:
        raise ValueError('Physical rows must be independent modulo original CRC')
    return {j:(np.flatnonzero(reduced[i,:j]),reduced[i,n:]) for i,j in enumerate(piv)}


def union_scl(code,llr,rules,sectors,width):
    if sectors==0:
        return np.empty((0,code.payload_bits),np.uint8),np.empty(0),{}
    index=np.full(code.n,-1,dtype=int)
    index[code.information]=np.arange(code.k)
    stats=Counter()

    def visit(alpha,metrics,hist,alive,start):
        length=alpha.shape[1]
        if length>1:
            half=length//2
            a,b=alpha[:,:half],alpha[:,half:]
            left,cost,origin,h,live=visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b),metrics,hist,alive,start)
            right,end,par,h,live=visit(b[origin]+(1.-2.*left)*a[origin],cost,h,live,start+half)
            return np.c_[left[par]^right,right],end,origin[par],h,live
        j=index[start]
        if j<0:
            return np.zeros_like(alpha,dtype=np.uint8),metrics+np.logaddexp(0.,-alpha[:,0]),np.arange(len(metrics)),hist,alive
        conditions=None
        if j in rules:
            cols,rhs=rules[j]
            parity=np.bitwise_xor.reduce(hist[:,cols],axis=1,initial=np.uint8(0))
            conditions=(parity[:,None]^rhs).astype(bool)
            b0=np.any(alive&~conditions,axis=1);b1=np.any(alive&conditions,axis=1)
            if not np.all(b0|b1):
                raise RuntimeError('Dead region retained on a path')
            if not np.any(b0&b1):
                bit=b1.astype(np.uint8)
                hist[:,j]=bit
                stats['forced']+=len(bit)
                return bit[:,None],metrics+np.logaddexp(0.,-(1.-2.*bit)*alpha[:,0]),np.arange(len(metrics)),hist,alive
            stats['split_pivot_parents']+=int(np.count_nonzero(b0&b1))
        costs=metrics[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))
        nchildren=costs.size
        if conditions is not None:
            costs[~b0,0]=np.inf;costs[~b1,1]=np.inf
            nchildren=int(np.count_nonzero(b0)+np.count_nonzero(b1))
        selected=np.argsort(costs.ravel(),kind='stable')[:min(width,nchildren)]
        origin,bit=selected//2,(selected%2).astype(np.uint8)
        next_hist=hist[origin].copy();next_hist[:,j]=bit
        next_alive=alive[origin] if conditions is None else alive[origin]&(conditions[origin]==bit[:,None])
        stats['children']+=nchildren;stats['pruned_children']+=nchildren-len(selected)
        stats['largest_label_mask_bytes']=max(stats['largest_label_mask_bytes'],next_alive.nbytes)
        return bit[:,None],costs.ravel()[selected],origin,next_hist,next_alive

    enc,metrics,_,data,live=visit(llr[None],np.zeros(1),np.zeros((1,code.k),np.uint8),np.ones((1,sectors),bool),0)
    payloads=data[:,:code.payload_bits]
    if not np.all(live.sum(axis=1)==1) or not np.array_equal(code.encode(payloads),enc) or len(np.unique(data,axis=0))!=len(data):
        raise RuntimeError('Affine union produced invalid, ambiguous or repeated full words')
    order=np.argsort(metrics,kind='stable')
    return payloads[order],metrics[order],dict(stats)


def query(s,p,llr,mats,mode):
    started=time.perf_counter()
    chosen,patterns,mass=cover(mats,llr,128)
    if mode=='hamming':
        patterns=fixed_weight(len(chosen),128)
    elif mode!='weighted':
        raise ValueError('Require weighted or hamming cover')
    hard=(llr[chosen]<0).astype(np.uint8)
    rules=coset_rules(mats,chosen,hard,patterns)
    setup=time.perf_counter()-started
    tic=time.perf_counter()
    payloads,metrics,stats=union_scl(s.model.code,llr,rules,len(patterns),128)
    search=time.perf_counter()-tic
    tic=time.perf_counter()
    encoded=s.model.code.encode(payloads)
    signs=1.-2.*encoded
    field=np.einsum('ij,j->i',signs,llr)*.5
    if not np.allclose(np.logaddexp(.5*llr,-.5*llr).sum()-field,metrics,atol=5e-10,rtol=0):
        raise RuntimeError('Physical likelihoods differ from final polar metrics')
    vals=s.model.amplitudes[p]
    best=int(np.argmax(field));score=float(field[best]-vals@vals/(2*s.noise_var)-s.model.B*np.log(2.))
    ids=[s.model.word(p,w) for w in payloads]
    true_error_mass=math.exp(logsumexp([-sum(abs(llr[chosen[j]]) for j in range(len(chosen)) if (e>>j)&1) for e in patterns])-
                             np.logaddexp(0.,-np.abs(llr[chosen])).sum())
    if mode=='weighted' and abs(true_error_mass-mass)>1e-10:
        raise RuntimeError('Cover probability mismatch')
    return dict(ids=ids,selected=[ids[best]] if score>0 else [],score=score,chosen=chosen.tolist(),masks=patterns,
                hard=hard.tolist(),mass=true_error_mass,dimension=s.model.b-len(chosen),stats=stats,
                setup_seconds=setup,beam_seconds=search,score_seconds=time.perf_counter()-tic)


def finite():
    rng=np.random.default_rng(169131)
    code=PolarCode(4,16,8,16);mats=ChipRows(code)
    words=np.array(list(itertools.product((0,1),repeat=4)),np.uint8)
    encoded=code.encode(words)
    checked=0
    for i in range(40):
        llr=rng.normal(0,2,16)
        j,errors,mass=cover(mats,llr,4)
        c=(llr[j]<0).astype(np.uint8);weights=np.abs(llr[j])
        ordered=sorted((sum(weights[q] for q in range(len(j)) if mask>>q&1),mask) for mask in range(1<<len(j)))
        assert errors==[m for _,m in ordered[:4]]
        np.testing.assert_allclose(mass,sum(np.exp(-v) for v,_ in ordered[:4])/sum(np.exp(-v) for v,_ in ordered),atol=1e-14)
        assert fixed_weight(len(j),4)==sorted(range(1<<len(j)),key=lambda x:(x.bit_count(),x))[:4]
        exact=-np.logaddexp(0.,-(1.-2.*encoded)*llr).sum(axis=1)
        for masks in ([],errors[:1],errors,list(range(1<<len(j)))):
            rules=coset_rules(mats,j,c,masks)
            got,pm,_=union_scl(code,llr,rules,len(masks),16)
            expected=[k for k in range(16) if sum(int(w)<<q for q,w in enumerate(encoded[k,j]^c)) in masks]
            expected=sorted(expected,key=lambda k:-exact[k])
            assert [integer(v) for v in got]==expected
            np.testing.assert_allclose(pm,-exact[expected],atol=1e-12)
            checked+=1
    for _ in range(12):
        # All independent subsets of a short ranked menu, including dependencies.
        cols=rng.choice(16,7,replace=False);llr=rng.normal(0,1.2,7)
        class Menu:
            keys=[mats.keys[i] for i in cols]
        j,_,_=cover(Menu(),llr,2)
        best=0
        for bits in itertools.product((False,True),repeat=7):
            subset=np.flatnonzero(bits)
            basis,_=independent_rows(Menu.keys,subset)
            if len(basis)!=len(subset):continue
            w=np.abs(llr[subset]);prob=np.exp(-np.logaddexp(0.,-w).sum())
            sums=sorted(sum(w[i] for i in range(len(w)) if e>>i&1) for e in range(1<<len(w)))
            if prob*sum(np.exp(-v) for v in sums[:2])>=.5:best=max(best,len(w))
        assert len(j)==best
    return dict(exact_union_lists=checked,exact_top_mass=40,matroid_top_mass=12)
