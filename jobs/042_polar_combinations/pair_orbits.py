"""Successive list decoding of two CRC/polar words, optionally quotiented by exchange."""
from collections import Counter
import numpy as np
from scipy.special import logsumexp

from baselines.polar import append_crc

SYMBOLS=np.arange(4,dtype=np.uint8)
XOR=SYMBOLS[:,None]^SYMBOLS[None,:]


def decode(code,channel,width,*,quotient):
    b=code.payload_bits
    if width<1 or channel.shape!=(code.n,4) or not np.isfinite(channel).all():
        raise ValueError("Require four finite likelihoods per polar chip")
    if quotient and not np.array_equal(channel[:,1],channel[:,2]):
        raise ValueError("The pair law must be exchange-invariant")
    pos=np.full(code.n,-1,dtype=int);pos[code.information]=np.arange(code.k)
    crc=append_crc(np.eye(b,dtype=np.uint8),code.crc_bits)[:,b:]
    work=Counter()
    def visit(alpha,metric,hist,split,start):
        paths,n=alpha.shape[:2];work['entries']+=alpha.size
        if n==1:
            index=pos[start];parents=np.arange(paths)
            score=metric[:,None]+(logsumexp(alpha[:,0],axis=1)[:,None]-alpha[:,0])
            if 0<=index<b:
                if quotient:
                    score[~split,2]=np.inf
                    score[~split,1]-=np.log(2.)
                chosen=np.argsort(score,axis=None,kind='stable')[:min(width,np.isfinite(score).sum())]
                pr=chosen//4;sym=(chosen%4).astype(np.uint8);hist=hist[pr]
                hist[:,0,index]=sym>>1;hist[:,1,index]=sym&1
                split=split[pr]|(sym==1)|(sym==2)
            else:
                pr=parents
                if index<0:sym=np.zeros(paths,dtype=np.uint8)
                else:
                    check=(hist@crc[:,index-b])%2
                    sym=(2*check[:,0]+check[:,1]).astype(np.uint8)
            return sym[:,None],score[pr,sym],hist,split,pr
        half=n//2;a=alpha[:,:half];d=alpha[:,half:]
        minus=np.logaddexp.reduce(a[:,:,XOR]+d[:,:,None,:],axis=3)
        left,cost,hist,split,orig=visit(minus,metric,hist,split,start)
        a=a[orig];d=d[orig]
        idx=left[:,:,None]^SYMBOLS
        plus=np.take_along_axis(a,idx,axis=2)+d
        right,cost,hist,split,back=visit(plus,cost,hist,split,start+half)
        return np.concatenate((left[back]^right,right),axis=1),cost,hist,split,orig[back]
    original=channel-logsumexp(channel,axis=1,keepdims=True)
    beta,cost,hist,split,_=visit(original[None],np.zeros(1),np.zeros((1,2,b),np.uint8),np.zeros(1,bool),0)
    actual=code.encode(hist)
    if not np.array_equal(beta,(actual[:,0]<<1)|actual[:,1]):
        raise ArithmeticError("Pair recursion changed the physical code")
    return hist,cost,work


def physical_pairs(model,p,at_channel,payloads,limit):
    pool={}
    for chunk in np.array_split(payloads,max(1,len(payloads)//64)):
        coded=model.code.encode(chunk);syms=(coded[:,0]<<1)|coded[:,1]
        score=at_channel[np.arange(model.code.n)[None,:],syms].sum(1)
        for u,logw in zip(chunk,score,strict=True):
            words=tuple(sorted(model.word(p,t) for t in u))
            value=float(logw)+(np.log(2.) if words[0]!=words[1] else 0.)
            pool[words]=value
    return sorted(pool,key=lambda pair:(-pool[pair],pair))[:limit]
