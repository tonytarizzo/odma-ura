"""Score every CRC-legal odd XOR directly on packed physical chips."""
from functools import lru_cache
import time
import numpy as np
from alternative_sparse import patterns,syndrome
from alternative_sparse_cache import prefix
from alternative_receiver import context,post
from baselines.polar import polar_transform


def representations(paths,b,c,cap):
    n=len(paths); checks=syndrome(paths,b,c)
    pairs,triples=patterns(n)
    pair_s=checks[pairs[:,0]] ^ checks[pairs[:,1]]
    tri_s=checks[triples[:,0]] ^ checks[triples[:,1]] ^ checks[triples[:,2]]
    scale=n+1
    pair_key=pair_s.astype(np.int64)*scale+pairs[:,0]
    order=np.argsort(pair_key,kind='stable')
    bounds=np.r_[0,np.cumsum(np.bincount(pair_s,minlength=1<<c))]
    active=np.flatnonzero(bounds[tri_s+1]!=bounds[tri_s])
    starts=np.searchsorted(pair_key[order],tri_s[active].astype(np.int64)*scale+triples[active,2]+1)
    sizes=bounds[tri_s[active]+1]-starts
    single=np.flatnonzero(checks==0)[:,None]
    three=triples[tri_s==0]
    counts=[len(single),len(three),int(sizes.sum())]
    if sum(counts)>cap:
        return [],counts
    keep=sizes>0; sizes,starts,active=sizes[keep],starts[keep],active[keep]
    groups=np.repeat(np.arange(len(sizes)),sizes)
    offsets=np.arange(len(groups))-np.repeat(np.cumsum(sizes)-sizes,sizes)
    five=np.column_stack((triples[active[groups]],pairs[order[starts[groups]+offsets]]))
    return [single,three,five],counts


_BYTE_SIGNS=.5-np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).astype(float)


def packed_winner(code,llr,paths,cap=131072):
    tick=time.perf_counter()
    choices,counts=representations(paths,code.payload_bits,code.crc_bits,cap)
    joined=time.perf_counter()-tick
    if sum(counts)==0 or not choices:
        return None,None,dict(combinations=counts,join_seconds=joined,query_seconds=time.perf_counter()-tick)
    u=np.zeros((len(paths),code.n),np.uint8);u[:,code.information]=paths
    chips=np.packbits(polar_transform(u),axis=1)
    padded_llr=np.pad(llr,(0,8*chips.shape[1]-code.n)).reshape(-1,8)
    table=padded_llr@_BYTE_SIGNS.T
    blocks=np.arange(len(table))
    # The bound covers separate accumulation of a 512-chip dot and 64 block sums in float64.
    tolerance=16*(code.n+len(table))*np.finfo(float).eps*max(1.,np.abs(llr).sum())
    best_score=-np.inf;best_bits=None
    for index in choices:
        for i in range(0,len(index),2048):
            group=index[i:i+2048]
            words=chips[group[:,0]].copy()
            for j in range(1,group.shape[1]):words ^= chips[group[:,j]]
            scores=table[blocks,words].sum(axis=1)
            near=group[scores>=max(best_score,scores.max())-tolerance]
            if not len(near):continue
            shortlisted=np.bitwise_xor.reduce(paths[near],axis=1)[:,:code.payload_bits]
            shortlisted=np.unique(shortlisted,axis=0)
            exact=.5*np.einsum('ij,j->i',1.-2.*code.encode(shortlisted),llr,optimize=False)
            k=int(np.argmax(exact));val=exact[k]
            if val>best_score or (val==best_score and shortlisted[k].tobytes()<best_bits.tobytes()):
                best_bits,best_score=shortlisted[k].copy(),val
    return best_bits,float(best_score),dict(combinations=counts,join_seconds=joined,query_seconds=time.perf_counter()-tick)


def terminal(s,p,llr,paths):
    winner,score,stats=packed_winner(s.model.code,llr,paths)
    penalty=s.model.amplitudes[p]@s.model.amplitudes[p]/(2*s.noise_var)+s.model.B*np.log(2.)
    return ([] if score is None or score<=penalty else [s.model.word(p,winner)]),stats


def run(scenario):
    start=time.perf_counter()
    out,old,cap=prefix(scenario);extra={}
    if sum(v for _,v in old['cancellation_action'])==scenario.k-1:
        p,llr,fit=context(scenario,old);paths,narrow=cap.query(scenario,p,llr)
        picked,extra=terminal(scenario,p,llr,paths)
        out,update=post(scenario,old,fit,narrow+picked)
        old.update(update)
        extra.update(pattern=p,admitted=picked)
    return out,{**old,'capture':cap.stats(),'sparse_repair':extra,'total_seconds':time.perf_counter()-start}
