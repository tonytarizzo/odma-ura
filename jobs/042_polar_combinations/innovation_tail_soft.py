"""Reliability-adapted independent equations on the final physical length-64 suffix channel."""
from functools import lru_cache
import numpy as np
from innovation_tail import actual


def row_keys(tail):
    return (tail.gen[tail.prefix:,-1,:].T.astype(np.uint64)@(1<<np.arange(tail.code.payload_bits-tail.prefix,dtype=np.uint64))).tolist()


def representation(keys,order,k,full=True):
    piv={};basis=[]
    for idx in order:
        val=keys[idx];expr=0
        while val and (b:=val.bit_length()-1) in piv:
            val^=piv[b][0];expr^=piv[b][1]
        if val:
            piv[val.bit_length()-1]=(val,expr^(1<<len(basis)));basis.append(int(idx))
            if len(basis)==k:break
    if len(basis)!=k:raise ValueError('Rank-deficient suffix map')
    if not full:return np.array(basis)
    def expression(v):
        expr=0
        while v:
            x,a=piv[v.bit_length()-1];v^=x;expr^=a
        return expr
    bit=np.arange(k,dtype=np.uint64)
    def binary_expr(items):return ((np.asarray(items,dtype=np.uint64)[:,None]>>bit)&1).astype(np.uint8)
    enc=binary_expr([expression(v) for v in keys]).T
    inv=binary_expr([expression(1<<j) for j in range(k)])
    return np.array(basis),enc,inv


def best_suffix(z,basis,enc,inv):
    observed=(z[basis]<0).astype(np.uint8);zero=observed@enc%2;f=z*(1.-2*zero)
    base=f.sum()/2;mat=enc.astype(float);cost=mat@f
    a,b=np.triu_indices(len(basis),k=1)
    intersect=(mat*f)@mat.T
    values=np.r_[base,base-cost,base-cost[a]-cost[b]+2*intersect[a,b]]
    opts=[]
    for end in (1,len(basis)+1,len(values)):
        j=int(np.argmax(values[:end]));bits=observed.copy()
        if 0<j<=len(basis):bits[j-1]^=1
        elif j>len(basis):
            d=j-len(basis)-1;bits[[a[d],b[d]]]^=1
        opts.append((float(values[j]),inv@bits%2))
    return opts


def finite():
    from innovation_tail import Tail,PolarCode,binary
    rng=np.random.default_rng(42137);n=0
    for c,l in [(PolarCode(6,16,4),8),(PolarCode(10,32,4),16)]:
        t=Tail(c,l,1);k=c.payload_bits-t.prefix;keys=row_keys(t);data=binary(np.arange(1<<k),k)
        legal=data@t.gen[t.prefix:,-1,:]%2
        for _ in range(24):
            z=rng.normal(size=l);idx,E,I=representation(keys,np.argsort(-abs(z),kind='stable'),k)
            opts=best_suffix(z,idx,E,I);dist=np.count_nonzero((z[idx]<0)!=legal[:,idx],axis=1)
            for r,(v,x) in enumerate(opts):
                v_all=(1.-2*legal)@z/2;v_all[dist>r]=-np.inf
                np.testing.assert_allclose(v,v_all.max(),atol=3e-14)
                np.testing.assert_array_equal(x,data[np.argmax(v_all)]);n+=1
    return dict(exhaustive_order_optima=n)


if __name__=='__main__':print(finite())
