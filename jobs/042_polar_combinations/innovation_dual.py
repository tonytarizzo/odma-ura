"""Product of exact local sign projections for terminal selection in the balanced ODMA model."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/'jobs/041_polar_search')]
from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_two_raw import run as two_raw
from provisional import added
from provisional_rate import rate_score


@lru_cache(maxsize=4)
def components(keys):
    """Join all generator-row relations of weight <=4. Enumerate each induced local code and its dual."""
    parent=list(range(len(keys)))
    def find(j):
        while j!=parent[j]:
            parent[j]=parent[parent[j]]
            j=parent[j]
        return j
    def join(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[b]=a
    unique={}
    groups=defaultdict(list)
    for j,x in enumerate(keys):
        if not x:continue
        if x in unique:join(j,unique[x])
        else:unique[x]=j
    pair={}
    for x,i in unique.items():
        for y,j in unique.items():
            if j<=i:continue
            z=x^y
            if z in unique:
                join(i,j);join(i,unique[z])
            if z in pair:
                a,b=pair[z]
                join(i,j);join(i,a);join(i,b)
            else:pair[z]=(i,j)
    for j,x in enumerate(keys):
        if x:groups[find(j)].append(j)
    blocks=[]; dual_by_size=defaultdict(list); rank=0
    for g,idx in enumerate(groups.values()):
        if len(idx)>16:raise ValueError('Connected projected component too large for local enumeration')
        words={0}
        for k in range(max(keys).bit_length()):
            v=sum(((keys[j]>>k)&1)<<l for l,j in enumerate(idx))
            if v not in words:words.update([w^v for w in words])
        symbols=np.array([[(w>>l)&1 for l in range(len(idx))] for w in sorted(words)],dtype=float)
        r=len(words).bit_length()-1
        for d in range(1,1<<len(idx)):
            if any((d&w).bit_count()%2 for w in words):continue
            indices=[j for l,j in enumerate(idx) if (d>>l)&1]
            dual_by_size[len(indices)].append((g,indices))
        blocks.append((np.array(idx),symbols));rank+=r
    # At each nonzero weight pack as contiguous columns, with a dense local map back to the component.
    packed=[]
    for wt,terms in dual_by_size.items():
        by_group=defaultdict(list)
        for g,support in terms:by_group[g].append(support)
        for t in range(max(map(len,by_group.values()))):
            group=np.array([g for g,words in by_group.items() if len(words)>t],dtype=int)
            ix=np.array([by_group[g][t] for g in group])
            packed.append((group,ix))
    return dict(blocks=blocks,packed=packed,rank=rank,fixed=np.flatnonzero(np.array(keys,dtype=object)==0))


def logcosh(x):
    return np.logaddexp(x,-x)-math.log(2.)


def score_fields(fields,structure):
    """Log E exp(t·signs) for independent and locally constrained sign laws; both are normalized."""
    lc=logcosh(fields)
    indep=lc.sum(axis=1)
    fixed=structure['fixed']
    if len(fixed):indep+=(fields[:,fixed]-lc[:,fixed]).sum(axis=1)
    sums=np.ones((len(fields),len(structure['blocks'])))
    tanh=np.tanh(fields)
    for group,ix in structure['packed']:
        sums[:,group]+=np.prod(tanh[:,ix],axis=-1)
    ill=sums<1e-6
    sums[ill]=1.
    floors=np.log(sums)
    for row,g in zip(*np.nonzero(ill)):
        idx,words=structure['blocks'][g]
        local=fields[row,idx]
        floors[row,g]=logsumexp((1.-2*words)@local)-math.log(len(words))-lc[row,idx].sum()
    return indep,indep+floors.sum(axis=1)


def raw_choices(s,fitted,raw,structure,previous):
    m=s.model;v=s.noise_var+max(0,s.k-fitted.total()-1)/m.n
    mag=np.empty(m.p);base=np.empty(m.p);dual=np.empty(m.p)
    start=time.perf_counter()
    mag[:]=np.abs(raw[m.positions]).sum(1)
    magnitude_seconds=time.perf_counter()-start
    start=time.perf_counter()
    for k in range(0,m.p,128):
        end=min(m.p,k+128);a=m.amplitudes[k:end];y=raw[m.positions[k:end]]
        fields=a*y/v
        base[k:end],dual[k:end]=score_fields(fields,structure)
        shift=(a*a).sum(1)/(2*v)
        base[k:end]-=shift;dual[k:end]-=shift
    block_seconds=time.perf_counter()-start
    for p,hsh in previous:
        llr,_=cavity_query(s,fitted,raw,p)
        if hashlib.sha256(llr.tobytes()).hexdigest()==hsh:mag[p]=base[p]=dual[p]=-np.inf
    return {k:(int(np.argmax(a)),None) for k,a in [('magnitude',mag),('folded',base),('raw_dual',dual)]},dict(
        magnitude_seconds=magnitude_seconds,block_seconds=block_seconds,magnitude_max=float(mag.max()),
        folded_max=float(base.max()),dual_max=float(dual.max()),dual_corrects_top=float(dual.max()-dual[base.argmax()]))


def logexpm1(x):
    return x+np.log(-np.expm1(-x)) if x>0 else -np.inf


def alternative_odds(ell,structure,bits,copies):
    tail=-np.inf
    for ix,words in structure['blocks']:
        local=logsumexp(-(words[1:]@ell[ix]))
        tail=np.logaddexp(local,tail+np.logaddexp(0.,local))
    R=structure['rank']
    return float(math.log(copies)+logexpm1(bits*math.log(2.))-logexpm1(R*math.log(2.))+tail)


def occupied_choices(s,bank,fitted,raw,structure):
    m=s.model;v=s.noise_var+(s.k-fitted.total())/m.n;free=np.asarray(m.keys,dtype=object)!=0
    rate={};dual={};weak={}
    start=time.perf_counter()
    # Batch candidates by pattern only after aligning each with its own fitted sign vector.
    ids=sorted(fitted);fields=np.empty((len(ids),len(free)))
    for j,w in enumerate(ids):
        ix,phi=bank.atoms[w];z=raw[ix]+phi
        rate[w]=rate_score(z,phi,free,v,m.b,fitted[w])
        weak[w]=-float(raw[ix]@phi)
        fields[j]=2*z*phi/v
    control_seconds=time.perf_counter()-start
    start=time.perf_counter()
    tail=np.full(len(ids),-np.inf)
    for ix,words in structure['blocks']:
        local=logsumexp(-fields[:,ix]@words[1:].T,axis=1)
        tail=np.logaddexp(local,tail+np.logaddexp(0.,local))
    for w,x in zip(ids,tail):
        dual[w]=float(math.log(fitted[w])+logexpm1(m.b*math.log(2.))-logexpm1(structure['rank']*math.log(2.))+x)
    dual_seconds=time.perf_counter()-start
    out={}
    for k,score in [('weak',weak),('rate',rate),('occ_dual',dual)]:
        w=min(ids,key=lambda w:(-score[w],w));out[k]=(m.split(w)[0],w)
    return out,dict(rate_max=max(rate.values()),dual_max=max(dual.values()),control_seconds=control_seconds,dual_seconds=dual_seconds,
                    rate_dual_gap=max(dual.values())-dual[out['rate'][1]])


def query(s,words,fitted,raw,code,query):
    p,w=query
    llr,_=cavity_query(s,fitted,raw,p,word=w)
    payloads,metrics=code.decode_list(llr)
    ids=[s.model.word(p,x) for x in payloads]
    bank=CountBank(s,words);fit=added(bank,fitted,ids)
    out,_=support_completion(s,fit,bank.words)
    return out,bank.words,dict(pattern=p,word=w,ids=ids,llr=hashlib.sha256(llr.tobytes()).hexdigest(),fit=sorted(fit.items()))
