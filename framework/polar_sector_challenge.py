"""Evaluate a joined polar-column projection using shared binary characters."""
from functools import lru_cache
import math
import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode


def walsh(x):
    out=np.array(x,dtype=float,copy=True)
    width=1
    while width<out.shape[-1]:
        blocks=out.reshape(*out.shape[:-1],-1,2*width)
        left=blocks[...,:width].copy();right=blocks[...,width:].copy()
        blocks[...,:width]=left+right;blocks[...,width:]=left-right
        width*=2
    return out


class ColumnProjection:
    def __init__(self,generator,early,lanes=8):
        b,n=generator.shape
        if not 0<=early<=b or not 1<=lanes<=8 or n%lanes:raise ValueError("Invalid column partition")
        self.columns=[];self.b=b;self.lanes=lanes;self.early=early
        packed=np.packbits(generator.reshape(b,lanes,n//lanes),axis=1)[:,0,:].astype(int)
        pivot={};suffix_rank=0
        def sector_bits(mask):
            value=0
            while mask:
                j=mask.bit_length()-1
                if j not in pivot:
                    fresh=1<<len(pivot);pivot[j]=(mask,value^fresh);return fresh
                key,representation=pivot[j];mask^=key;value^=representation
            return value
        for j in range(n//lanes):
            future={0}
            for key in packed[early:,j]:
                if int(key) not in future:future.update([x^int(key) for x in future])
            suffix_rank+=len(future).bit_length()-1
            tags={x:0 for x in future};phases=[0]
            for key in packed[:early,j]:
                k=int(key)
                if k not in tags:
                    size=len(phases);tags.update({x^k:i+size for x,i in list(tags.items())})
                    phases+=[x^k for x in phases]
            dim=len(phases).bit_length()-1
            masks=[sum(((tags[int(k)]>>t)&1)<<i for i,k in enumerate(packed[:early,j])) for t in range(dim)]
            global_masks=[sector_bits(key) for key in masks];characters=[0]
            for key in global_masks:characters+=[x^key for x in characters]
            groups=np.array([sorted(x^p for x in future) for p in phases],dtype=np.uint8)
            chips=np.unpackbits(groups[:,:,None],axis=2)[:,:,:lanes].astype(float)
            self.columns.append((chips,np.array(characters,dtype=int)))
        self.rank=len(pivot);self.dimension=suffix_rank+self.rank
        if self.rank>16:raise ValueError("Declared global sector budget exceeds sixteen bits")

    def relative(self,field,*,direct=False):
        m=field.shape[0]
        if field.shape[1:]!=(self.lanes,len(self.columns)):raise ValueError("Field and column projection shape disagree")
        size=1<<self.rank;coef=np.zeros((m,size));log_tail=np.full(m,-np.inf)
        if direct: labels=np.arange(size);sectors=np.zeros_like(coef)
        for j,(chips,characters) in enumerate(self.columns):
            t=(-field[:,:,j]@chips.reshape(-1,self.lanes).T).reshape(m,*chips.shape[:2])
            local=logsumexp(t,axis=2)
            if t.shape[2]>1:
                log_rest=logsumexp(t[:,0,1:],axis=1)
                log_tail=np.logaddexp(log_rest,log_tail+np.logaddexp(0.,log_rest))
            if direct:
                tag=np.zeros(size,dtype=int)
                for bit in range((len(characters)-1).bit_length()):
                    parity=np.fromiter(((int(z)&int(characters[1<<bit])).bit_count()%2 for z in labels),dtype=int,count=size)
                    tag|=parity<<bit
                sectors+=local[:,tag]
            else:
                # Local quotient bits are independent; their distinct character indices need no repeated-index reduction.
                coef[:,characters]+=walsh(local)/len(characters)
        if not direct:sectors=walsh(coef)
        sectors[:,0]=log_tail
        return logsumexp(sectors,axis=1)


@lru_cache(maxsize=3)
def projection(b,n,crc):
    code=PolarCode(b,n,crc,128)
    if n!=512:raise ValueError("The fixed first-five-constituent policy requires length 512")
    early=int(np.sum(code.information[:b]<320))
    return code,ColumnProjection(code.encode(np.eye(b,dtype=np.uint8)),early)


def select(s,bank,counts,r):
    m=s.model;code,plan=projection(m.b,m.code.n,m.code.crc_bits)
    if type(m.code) is not PolarCode or not np.array_equal(code.information,m.code.information):
        raise ValueError("Expected original polar layout")
    words=sorted(counts);v=s.noise_var+(s.k-counts.total())/m.n
    field=np.stack([2*(r[at]+x)*x/v for at,x in (bank.atoms[w] for w in words)]).reshape(len(words),8,64)
    odds=plan.relative(field)+math.log((1<<m.b)-1)-math.log((1<<plan.dimension)-1)+np.log([counts[w] for w in words])
    i=int(odds.argmax());return words[i],float(odds[i])


def finish(s,output,meta):
    """Reconstruct the member selected by the geometry-derived complete alternative law."""
    from collections import Counter
    import time
    from framework.polar_count_cavity import cavity_query
    from framework.polar_count_feedback import support_completion
    from framework.polar_full_pattern import CountBank
    start=time.perf_counter();fit=Counter(dict(meta['cancellation_action']))
    if not meta['complete'] or fit.total()>s.k:raise ValueError("Invalid fitted prefix")
    trace=dict(issued=False)
    if fit:
        bank=CountBank(s,meta['bank']);r=s.y-bank.matrix@bank.vector(fit)
        w,score=select(s,bank,fit,r);p,_=s.model.split(w)
        llr,_=cavity_query(s,fit,r,p,word=w)
        code=PolarCode(s.model.b,s.model.code.n,s.model.code.crc_bits,4096)
        payloads,_=code.decode_list(llr);ids=[s.model.word(p,u) for u in payloads]
        fresh,_=bank.extend(ids)
        if fresh:
            fit,log=bank.refit(fit)
            if not log['converged']:raise RuntimeError("Joined-sector refit exhausted the move cap")
        output,completion=support_completion(s,fit,bank.words)
        meta={**meta,'bank':bank.words,'cancellation_action':sorted(fit.items()),'support_completion':completion}
        trace.update(issued=True,selected=w,log_odds=score,pattern=p,ids=ids)
    return dict(output),{**meta,'sector_challenge':trace,'sector_seconds':time.perf_counter()-start}
