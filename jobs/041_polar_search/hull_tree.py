"""Exact projected-coordinate penalties at every polar subtree entrance on a fixed affine section."""

from collections import Counter
import itertools
import time
import numpy as np

from hull_search import equations,feasible,raw
from baselines.polar import PolarCode,append_crc,polar_transform
from framework.polar_tractable import integer


def tables(code,rules,root_only=False):
    free=np.array([i for i in range(code.k) if i not in rules],dtype=int)
    rows=np.zeros((1+len(free),code.k),np.uint8);rows[1:,free]=np.eye(len(free),dtype=np.uint8)
    for j,(cols,rhs) in sorted(rules.items()):
        rows[:,j]=np.bitwise_xor.reduce(rows[:,cols],axis=1,initial=np.uint8(rhs))
    streams=np.zeros((len(rows),code.n),np.uint8);streams[:,code.information]=rows
    streams[1:]^=streams[:1]
    given=code.information[free];table={}
    m=code.n
    while m>1:
        level=polar_transform(streams.reshape(len(rows),-1,m))
        for index,t in enumerate(range(0,code.n,m)):
            past=int(np.searchsorted(given,t))
            cols=np.flatnonzero(~np.any(level[1+past:,index],axis=0))
            if len(cols):
                coef=level[1:1+past,index][:,cols]
                active=np.flatnonzero(coef.any(axis=1))
                table[t,m]=(cols,level[0,index,cols],free[active],coef[active])
        if root_only:break
        m//=2
    return table


def tree_scl(code,llr,rules,table,width):
    if rules is None:
        return np.empty((0,code.payload_bits),np.uint8),np.empty(0),{}
    info=np.full(code.n,-1,int);info[code.information]=np.arange(code.k)
    stats=Counter()
    def visit(z,o,cost,h,t):
        nr,m=z.shape;origin=np.arange(nr)
        spec=table.get((t,m))
        if spec is not None:
            cols,base,free,coef=spec
            bits=(h[:,free]@coef)&1 if len(free) else np.zeros((nr,len(cols)),np.uint8)
            bits^=base
            add=-np.where(bits,o[:,cols],z[:,cols]).sum(axis=1)
            if not np.isfinite(add).all():
                # Every causal prefix can be extended into the same fixed section.
                raise ArithmeticError('Inconsistent ancestor and descendant affine consequences')
            cost=cost+add
            z=z.copy();o=o.copy()
            z[:,cols]=np.where(bits,-np.inf,0.);o[:,cols]=np.where(bits,0.,-np.inf)
            stats['pinned_path_symbols']+=bits.size
            stats['pinned_uncertain']+=int(np.count_nonzero(add))
        if m==1:
            j=info[t]
            if j<0 or j in rules:
                if j<0:bits=np.zeros(nr,np.uint8)
                else:
                    cols,rhs=rules[j];bits=np.bitwise_xor.reduce(h[:,cols],axis=1,initial=np.uint8(rhs));h[:,j]=bits
                score=cost-np.where(bits,o[:,0],z[:,0])
                if not np.isfinite(score).all():
                    raise ArithmeticError('Feasible causal leaf has zero probability')
                return bits[:,None],score,origin,h
            scores=cost[:,None]-np.c_[z[:,0],o[:,0]]
            order=np.argsort(scores.ravel(),kind='stable')[:min(width,int(np.isfinite(scores).sum()))]
            parent=order//2;bits=(order%2).astype(np.uint8)
            hist=h[parent].copy();hist[:,j]=bits
            return bits[:,None],scores.ravel()[order],parent,hist
        d=m//2;a0,b0=z[:,:d],z[:,d:];a1,b1=o[:,:d],o[:,d:]
        left,mc,pi,hist=visit(np.logaddexp(a0+b0,a1+b1),np.logaddexp(a0+b1,a1+b0),cost,h,t)
        gz=b0[pi]+np.where(left,a1[pi],a0[pi]);go=b1[pi]+np.where(left,a0[pi],a1[pi])
        normal=np.logaddexp(gz,go)
        if not np.all(np.isfinite(normal)):
            raise ArithmeticError('Impossible right channel for a retained left path')
        right,end,ri,hend=visit(gz-normal,go-normal,mc,hist,t+d)
        return np.c_[left[ri]^right,right],end,pi[ri],hend
    z=-np.logaddexp(0.,-llr);o=-np.logaddexp(0.,llr)
    enc,scores,_,data=visit(z[None],o[None],np.zeros(1),np.zeros((1,code.k),np.uint8),0)
    payload=data[:,:code.payload_bits]
    if not np.array_equal(enc,code.encode(payload)):
        raise RuntimeError('Invalid full ID on tree return')
    expected=np.logaddexp(0.,-(1.-2.*enc)*llr).sum(axis=1)
    np.testing.assert_allclose(scores,expected,atol=8e-10,rtol=0)
    order=np.argsort(scores,kind='stable')
    return payload[order],scores[order],dict(stats)


def query(s,p,llr,section,method):
    m=s.model;c=m.code
    tic=time.perf_counter()
    now=raw(m,llr,128) if section=='hull' else None
    learned=equations(c,now);table={} if learned is None else tables(c,learned,method=='root')
    setup=time.perf_counter()-tic
    tic=time.perf_counter();bits,score,stats=tree_scl(c,llr,learned,table,128);beam=time.perf_counter()-tic
    tic=time.perf_counter();ids=[m.word(p,v) for v in bits];pick=[];best=None
    if len(ids):
        field=.5*np.einsum('ij,j->i',1.-2.*c.encode(bits),llr)
        j=int(np.argmax(field));amp=m.amplitudes[p]
        best=float(field[j]-.5*(amp@amp)/s.noise_var-m.B*np.log(2.))
        if best>0:pick=[ids[j]]
    return dict(ids=ids,selected=pick,best=best,table_symbols=sum(len(v[0]) for v in table.values()),
                table_bytes=sum(a.nbytes for v in table.values() for a in v),stats=stats,
                setup=setup,beam=beam,scoring=time.perf_counter()-tic)


def finite():
    from hull_hard import conditioned_scl
    rng=np.random.default_rng(488542)
    code=PolarCode(4,16,8,16)
    src=np.array(list(itertools.product((0,1),repeat=4)),np.uint8)
    data=append_crc(src,8);us=np.zeros((16,16),np.uint8);us[:,code.information]=data
    enc=code.encode(src);checks=0;groups=0
    for k in range(70):
        rawpts=rng.integers(2,size=(rng.integers(1,14),12),dtype=np.uint8)
        rawpts[0]=data[k%16]
        r=equations(code,rawpts if k%4 else None);ta=tables(code,r);pin=tables(code,r,True)
        mask=np.array([feasible(w,r) for w in data])
        for m in [2,4,8,16]:
            for t in range(0,16,m):
                values=polar_transform(us[mask,t:t+m]);prefix=data[mask][:,code.information<t]
                for key in np.unique(prefix,axis=0):
                    take=np.all(prefix==key,axis=1);v=values[take];known=np.flatnonzero(np.all(v==v[0],axis=0))
                    cols,base,ix,coef=ta.get((t,m),(np.array([],int),np.array([],np.uint8),np.array([],int),np.zeros((0,0),np.uint8)))
                    assert np.array_equal(known,cols)
                    assert np.array_equal((data[mask][take][:1,ix]@coef)[0]%2^base,v[0,known])
                    groups+=1
        ell=rng.normal(0,2,16)
        phys=np.logaddexp(0.,-(1.-2.*enc)*ell).sum(axis=1)
        truth=np.flatnonzero(mask);truth=truth[np.argsort(phys[truth])]
        for width in (1,3,16):
            a,sa,_=tree_scl(code,ell,r,ta,width);b,sb,_=tree_scl(code,ell,r,pin,width)
            root_values=pin.get((0,16),(np.array([],int),np.array([],np.uint8)))
            oracle,os,_=conditioned_scl(code,ell,r,root_values[0],root_values[1],width)
            assert np.array_equal(oracle,b);np.testing.assert_allclose(sb,os,atol=2e-13)
            assert all(mask[int(integer(x))] for x in a)
            if width==16:
                assert list(map(integer,a))==truth.tolist();np.testing.assert_allclose(sa,phys[truth],atol=2e-13)
            checks+=1
    return dict(beam_cases=checks,exhaustive_node_prefixes=groups)
