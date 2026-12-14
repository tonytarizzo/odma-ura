"""Recover legal affine combinations of up to five raw terminal SCL leaves."""
from collections import Counter
import time
import numpy as np
from alternative_receiver import context,inner,wide,post,count_growth
from alternative_sparse import patterns,syndrome
from baselines.polar import polar_transform


def composites(paths,b,c,cap=131072):
    n=len(paths)
    checks=syndrome(paths,b,c)
    pairs,triples=patterns(n)
    ps=checks[pairs[:,0]]^checks[pairs[:,1]]
    ts=checks[triples[:,0]]^checks[triples[:,1]]^checks[triples[:,2]]
    # Skip vacant syndrome classes before searching the ordered first-pair boundary.
    scale=n+1
    pairkey=ps.astype(np.int64)*scale+pairs[:,0]
    order=np.argsort(pairkey,kind='stable'); sortedkey=pairkey[order]
    boundaries=np.r_[0,np.cumsum(np.bincount(ps,minlength=1<<c))]
    present=np.flatnonzero(boundaries[ts+1]!=boundaries[ts])
    starts=np.searchsorted(sortedkey,ts[present].astype(np.int64)*scale+triples[present,2]+1)
    sizes=boundaries[ts[present]+1]-starts; kept=sizes>0
    one=np.flatnonzero(checks==0); three=np.flatnonzero(ts==0)
    counts=[len(one),len(three),int(sizes.sum())]
    if sum(counts)>cap:
        return np.empty((0,b+c),np.uint8),counts
    # Whole streams fit in two binary words; XOR and deduplicate before physical encoding.
    packed=np.packbits(paths,axis=1)
    bytes_needed=packed.shape[1]
    packed=np.ascontiguousarray(np.pad(packed,((0,0),(0,(-bytes_needed)%8)))).view(np.uint64)
    def triple_words(s):
        ix=triples[s]
        return packed[ix[:,0]]^packed[ix[:,1]]^packed[ix[:,2]]
    sizes,starts,subset=sizes[kept],starts[kept],present[kept]
    groups=np.repeat(np.arange(len(sizes)),sizes)
    offsets=np.arange(len(groups))-np.repeat(np.cumsum(sizes)-sizes,sizes)
    binary=pairs[order[starts[groups]+offsets]]
    pieces=[packed[one],triple_words(three),triple_words(subset)[groups]^packed[binary[:,0]]^packed[binary[:,1]]]
    blob=np.ascontiguousarray(np.concatenate(pieces)).view('V'+str(packed.shape[1]*8)).ravel()
    compact=np.unique(blob).view(np.uint8).reshape(-1,packed.shape[1]*8)[:,:bytes_needed]
    return np.unpackbits(compact,axis=1)[:,:b+c],counts


def best(s,p,llr,paths):
    tick=time.perf_counter(); code=s.model.code
    streams,counts=composites(paths,code.payload_bits,code.crc_bits);joined=time.perf_counter()-tick
    if not len(streams):
        return [],streams[:,:code.payload_bits],dict(returned=0,combinations=counts,join_seconds=joined,query_seconds=time.perf_counter()-tick)
    scores=np.empty(len(streams))
    for i in range(0,len(streams),512):
        block=streams[i:i+512]
        u=np.zeros((len(block),code.n),np.uint8); u[:,code.information]=block
        x=polar_transform(u)
        scores[i:i+512]=.5*np.einsum('ij,j->i',1.-2.*x,llr,optimize=False)
    high=scores.max(); amp=s.model.amplitudes[p]
    if high>amp@amp/(2*s.noise_var)+s.model.B*np.log(2.):
        leaders=np.flatnonzero(scores==high)
        accepted=[min(s.model.word(p,streams[k,:code.payload_bits]) for k in leaders)]
    else: accepted=[]
    return accepted,streams[:,:code.payload_bits],dict(returned=len(streams),combinations=counts,join_seconds=joined,query_seconds=time.perf_counter()-tick)


def finish(s,base,old,augment):
    if not old['complete']:raise ValueError('Unfinished DEC-35')
    trace=None
    if sum(c for _,c in old['cancellation_action'])==s.k-1:
        p,llr,fit=context(s,old)
        paths,narrow=inner(s,p,llr)
        acquired,payload,trace=best(s,p,llr,paths)
        ordinary=wide(s,p,llr) if augment else narrow
        base,changes=post(s,old,fit,ordinary+acquired)
        trace.update(p=p,admitted=acquired)
        old={**old,**changes}
    return base,{**old,'sparse_repair':trace}


def run(scenario,*,augment=True):
    start=time.perf_counter()
    base,meta=count_growth(scenario)
    out,meta=finish(scenario,base,meta,augment)
    meta['total_seconds']=time.perf_counter()-start
    return out,meta
