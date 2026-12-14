"""Exact ODMA channel collapse at the last constituent, with an indexed complete CRC/polar syndrome."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import math
import numpy as np

from innovation_dual import PolarCode
from innovation_sector import binary


class Tail:
    def __init__(self,code,length,radius):
        self.code,self.length,self.radius=code,length,radius
        self.prefix=int(np.count_nonzero(code.information<code.n-length))
        k=code.payload_bits-self.prefix
        if not 0<k<length or length>64:raise ValueError('Unsupported final constituent')
        self.gen=code.encode(np.eye(code.payload_bits,dtype=np.uint8)).reshape(code.payload_bits,-1,length)
        assert np.all(self.gen[self.prefix:]==self.gen[self.prefix:,-1:, :])
        G=self.gen[self.prefix:,-1,:].T
        idx=[];A=G.copy();origin=np.arange(length)
        for j in range(k):
            p=j+int(np.flatnonzero(A[j:,j])[0]);A[[j,p]]=A[[p,j]];origin[[j,p]]=origin[[p,j]]
            active=np.flatnonzero(A[j+1:,j])+j+1;A[active]^=A[j]
        self.basis=origin[:k];others=origin[k:]
        aug=np.column_stack((G[self.basis],np.eye(k,dtype=np.uint8)))
        for j in range(k):
            p=j+int(np.flatnonzero(aug[j:,j])[0]);aug[[j,p]]=aug[[p,j]]
            active=np.flatnonzero(aug[:,j]);active=active[active!=j];aug[active]^=aug[j]
        self.inverse=aug[:,k:];H=np.zeros((length-k,length),np.uint8)
        H[:,others]=np.eye(len(others),dtype=np.uint8);H[:,self.basis]=G[others]@self.inverse%2
        assert not (H@G%2).any() and len(others)<63
        self.H=H;self.weights=1<<np.arange(len(others),dtype=np.int64);keys=(self.weights@H).tolist()
        self.lookup=defaultdict(list)
        for d in range(radius+1):
            for chosen in combinations(range(length),d):
                s=0
                for j in chosen:s^=keys[j]
                self.lookup[s].append(chosen)

    def collapse(self,prefixes,llr):
        offset=(prefixes@self.gen[:self.prefix].reshape(self.prefix,-1)%2).reshape(len(prefixes),-1,self.length)
        return ((1.-2*offset)*llr.reshape(1,-1,self.length)).sum(axis=1)

    def search(self,prefixes,alpha):
        phase=prefixes@self.gen[:self.prefix,-1,:]%2
        hard=(alpha*(1.-2*phase)<0).astype(np.uint8)
        syn=(hard@self.H.T%2)@self.weights
        paths=[];weights=[]
        for i,s in enumerate(syn):
            for err in self.lookup.get(int(s),[]):
                corrected=hard[i].copy()
                if err:corrected[np.asarray(err)]^=1
                payload=self.inverse@corrected[self.basis]%2
                assert np.array_equal(payload@self.gen[self.prefix:,-1,:]%2,corrected)
                paths.append(np.r_[prefixes[i],payload]);weights.append(len(err))
        return (np.stack(paths) if paths else np.empty((0,self.code.payload_bits),np.uint8)),np.array(weights,dtype=int)


@lru_cache(maxsize=1)
def actual():
    t=Tail(PolarCode(87,512,16,4096),64,3)
    assert t.prefix==51 and len(t.H)==28 and sum(map(len,t.lookup.values()))==43745
    return t


def parent_bank(code,llr,tail_length,width):
    """Use ordinary stable SC cuts up to the boundary; return its surviving physical prefixes and synthetic channel."""
    def visit(alpha,metrics,start):
        n=alpha.shape[1]
        if n==1:
            if code.frozen[start]:
                z=np.zeros((len(metrics),1),np.uint8)
                return z,z,metrics+np.logaddexp(0.,-alpha[:,0]),np.arange(len(metrics))
            both=metrics[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))
            sel=np.argsort(both.ravel(),kind='stable')[:width]
            b=(sel%2).astype(np.uint8)[:,None]
            return b,b,both.ravel()[sel],sel//2
        half=n//2;a,b=alpha[:,:half],alpha[:,half:]
        left,lu,cost,orig=visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b),metrics,start)
        right,ru,end,pr=visit(b[orig]+(1.-2.*left)*a[orig],cost,start+half)
        return np.c_[left[pr]^right,right],np.c_[lu[pr],ru],end,orig[pr]
    alpha=llr[None];metrics=np.zeros(1);hist=np.empty((1,0),np.uint8);start=0
    while alpha.shape[1]>tail_length:
        half=alpha.shape[1]//2;a,b=alpha[:,:half],alpha[:,half:]
        left,lu,metrics,orig=visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b),metrics,start)
        hist=np.c_[hist[orig],lu[:,~code.frozen[start:start+half]]]
        alpha=b[orig]+(1.-2.*left)*a[orig];start+=half
    return hist,alpha


def finite():
    rng=np.random.default_rng(42366);checks=0
    for code,length in [(PolarCode(6,16,4,256),8),(PolarCode(10,32,4,4096),16)]:
        obj=Tail(code,length,2);payloads=binary(np.arange(1<<code.payload_bits),code.payload_bits)
        encoded=code.encode(payloads)
        for _ in range(8):
            llr=rng.normal(size=code.n);parents,alpha=parent_bank(code,llr,length,1<<obj.prefix)
            assert len(parents)==1<<obj.prefix
            collapsed=obj.collapse(parents,llr);phase=parents@obj.gen[:obj.prefix,-1,:]%2
            np.testing.assert_allclose(alpha*(1.-2*phase),collapsed,atol=1e-14)
            recovered,ds=obj.search(parents,alpha)
            expected={}
            for x,c in zip(payloads,encoded):
                i=int(np.flatnonzero((parents==x[:obj.prefix]).all(axis=1))[0]);g=x[obj.prefix:]@obj.gen[obj.prefix:,-1,:]%2
                d=int(np.count_nonzero((collapsed[i]<0)!=g))
                if d<=2:expected[tuple(x.tolist())]=d
                # Same prefix, source-relative likelihood scores depend only on this conditional channel.
                e=llr@(1.-2*c)
                offset=x[:obj.prefix]@obj.gen[:obj.prefix].reshape(obj.prefix,-1)%2
                np.testing.assert_allclose(e-llr@(1.-2*offset),-2*g.astype(float)@collapsed[i],atol=3e-14)
            assert {tuple(w.tolist()):int(d) for w,d in zip(recovered,ds)}==expected
            checks+=len(payloads)
    t=actual()
    return dict(exhaustive_payload_likelihoods=checks,actual_index_masks=sum(map(len,t.lookup.values())),
                actual_distinct_syndromes=len(t.lookup),max_collision=max(map(len,t.lookup.values())))


if __name__=='__main__':print(finite())
