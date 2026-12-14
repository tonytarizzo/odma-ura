"""One-beam physical SCL with lookahead through the next length-64 constituent at the first 12 decisions."""
from functools import lru_cache
import math
import sys

import numpy as np
from scipy.special import logsumexp

from innovation_dual import ROOT
sys.path.insert(0,str(ROOT/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode,append_crc,polar_transform
from diagnose_cell_trellis import CountTrellis
from framework.polar_tractable import integer


def span(g):
    out={0}
    for x in np.packbits(g,axis=1).ravel():
        if int(x) not in out:out.update([int(x)^y for y in out])
    return np.array(sorted(out),dtype=np.uint8)


def binary(ids,width):
    return ((np.asarray(ids)[:,None]>>np.arange(width-1,-1,-1))&1).astype(np.uint8)


def column_section(sector_word,future):
    reps=np.min(np.bitwise_xor(np.arange(256,dtype=np.uint8)[:,None],future),axis=1)
    vals,which=np.unique(reps[sector_word],return_inverse=True)
    words=np.bitwise_xor(vals[:,None],future)
    signs=1.-2.*np.unpackbits(words[:,:,None],axis=2)
    return which.reshape(sector_word.shape),signs


class SectorProjection:
    def __init__(self):
        code=PolarCode(87,512,16)
        G=code.encode(np.eye(87,dtype=np.uint8)).reshape(87,8,64)
        prefix=binary(np.arange(4096),12)
        # The offset may depend on all 12 bits via CRC. Its column coset is checked below.
        offsets=np.packbits((prefix@G[:12].reshape(12,512)%2).reshape(-1,8,64),axis=1)[:,0,:]
        next_info=code.information[12:28]-320
        if min(next_info)<0 or max(next_info)>=64:raise ValueError('Unexpected first future constituent')
        unit=np.zeros((16,64),np.uint8);unit[np.arange(16),next_info]=1
        next_gen=polar_transform(unit)
        sc=np.zeros((192,512),np.uint8);sc[:,320:]=np.eye(192,dtype=np.uint8)
        unrestricted=polar_transform(sc).reshape(192,8,64)
        self.columns=[];self.ordinary=[];self.shortened=[]
        deficit=0
        for j in range(64):
            future=span(G[28:,:,j]);short=span(G[12:,:,j]);full=span(unrestricted[:,:,j])
            next_chips=np.packbits(G[12:28,:,j],axis=1)[:,0]
            rep=next_chips[next_gen[:,j].argmax()]
            if not next_gen[:,j].any():raise ValueError('A future constituent symbol is deterministic')
            # Differences with the same constituent bit must induce the same local affine image.
            assert all((int(x)^(int(rep) if bit else 0)) in future for x,bit in zip(next_chips,next_gen[:,j]))
            assert len(short)==2*len(future) and (len(future)==4 if j else len(future)==2)
            assert set(short)<=set(full) and (len(short)==len(full) if j else 2*len(short)==len(full))
            val=np.column_stack((offsets[:,j],offsets[:,j]^rep))
            self.columns.append(column_section(val,future));self.ordinary.append(column_section(offsets[:,j],full))
            self.shortened.append(column_section(offsets[:,j],short))
            deficit+=len(future).bit_length()-1
        self.dimension=12+16+deficit
        assert self.dimension==155
        keys=[integer(x) for x in next_gen.T];order=[int(f'{j:06b}'[::-1],2) for j in range(64)]
        self.trellis=CountTrellis(keys,order=order)
        self.edges=by_destination(self.trellis)
        self.next_gen=next_gen

    def score(self,llr,return_potentials=False):
        fields=llr.reshape(8,64).T/2
        table=np.empty((4096,64,2));ordinary=np.zeros(4096);short=np.zeros(4096)
        for j,field in enumerate(fields):
            for obj,out in [(self.columns[j],table[:,j]),(self.ordinary[j],ordinary),(self.shortened[j],short)]:
                ix,signs=obj
                scores=logsumexp(signs@field,axis=1)-math.log(signs.shape[1])
                if out.ndim==2:out[:]=scores[ix]
                else:out+=scores[ix]
        result=trellis_sum(table,self.trellis,self.edges)-16*math.log(2.)
        return (result,ordinary,short,table) if return_potentials else (result,ordinary,short)


def by_destination(trellis):
    edges=[]
    for table in trellis.edges:
        ins={}
        for source,targets in table.items():
            for dest,bit in targets:ins.setdefault(dest,[]).append((source,bit))
        a=np.array([ins[i] for i in range(len(ins))],dtype=int)
        assert a.ndim==3 and a.shape[1] in (1,2)
        edges.append(a)
    return edges


def trellis_sum(table,trellis,edges,batch=128):
    out=np.empty(len(table))
    for start in range(0,len(table),batch):
        local=table[start:start+batch];best=np.zeros((len(local),1))
        for j,edge in zip(trellis.order,edges):
            new=best[:,edge[:,0,0]]+local[:,j,edge[:,0,1]]
            if edge.shape[1]==2:new=np.logaddexp(new,best[:,edge[:,1,0]]+local[:,j,edge[:,1,1]])
            best=new
        out[start:start+batch]=best[:,0]
    return out


def selected(scores,width,count=None):
    ranked=np.argsort(-scores,kind='stable')
    if count is None:
        prob=np.exp(scores[ranked]-logsumexp(scores))
        count=int(np.searchsorted(np.cumsum(prob),1.-1./width))+1
    return ranked[:count]


def trie_decode(code,llr,sectors,prefix_bits,width):
    """Restrict allowed initial information bits. Every branch then pays the ordinary physical path metric."""
    prefixes={depth:np.unique(sectors>>(prefix_bits-depth)) for depth in range(1,prefix_bits+1)}
    info={int(j):i+1 for i,j in enumerate(code.information[:prefix_bits])}
    def visit(alpha,metric,start,ids):
        length=alpha.shape[1]
        if length==1:
            if code.frozen[start]:
                z=np.zeros((len(metric),1),np.uint8)
                return z,z,metric+np.logaddexp(0.,-alpha[:,0]),np.arange(len(metric)),ids
            both=metric[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))
            if start in info:
                possible=(ids[:,None]*2+np.array([0,1])).ravel()
                valid=np.flatnonzero(np.isin(possible,prefixes[info[start]]))
                if not len(valid):raise RuntimeError('Physical beam lost all trie sectors')
                pick=valid[np.argsort(both.ravel()[valid],kind='stable')[:width]]
                new=possible[pick]
            else:
                pick=np.argsort(both.ravel(),kind='stable')[:width];new=ids[pick//2]
            b=(pick%2).astype(np.uint8)[:,None]
            return b,b,both.ravel()[pick],pick//2,new
        h=length//2;a,b=alpha[:,:h],alpha[:,h:]
        left,lu,lm,orig,li=visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b),metric,start,ids)
        right,ru,rm,ro,ri=visit(b[orig]+(1.-2.*left)*a[orig],lm,start+h,li)
        return np.c_[left[ro]^right,right],np.c_[lu[ro],ru],rm,orig[ro],ri
    _,u,metric,_,_=visit(llr[None],np.zeros(1),0,np.zeros(1,dtype=int))
    data=u[:,code.information];payloads=data[:,:code.payload_bits]
    valid=np.flatnonzero((append_crc(payloads,code.crc_bits)==data).all(axis=1))
    idx=valid[np.argsort(metric[valid],kind='stable')]
    return payloads[idx],metric[idx]


@lru_cache(maxsize=1)
def geometry():
    return SectorProjection()
