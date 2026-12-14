"""Causal affine constraints inferred from an inner polar list, followed by a bounded second list search."""

from collections import Counter
import time
import numpy as np

import legal_repair as source
from baselines.polar import PolarCode, append_crc


def eliminate(matrix,columns):
    a=matrix.copy()
    pivots=[]
    for col in columns:
        at=len(pivots)
        rows=np.flatnonzero(a[at:,col])
        if not rows.size:
            continue
        r=at+rows[0]
        a[[at,r]]=a[[r,at]]
        selected=a[:,col].astype(bool)
        selected[at]=False
        a[selected]^=a[at]
        pivots.append(col)
    return a,pivots


def equations(code,paths=None):
    b,c=code.payload_bits,code.crc_bits
    n=b+c
    if not c:
        crc=np.empty((0,n+1),np.uint8)
    else:
        crc=np.pad(np.c_[append_crc(np.eye(b,dtype=np.uint8),c)[:,b:].T,np.eye(c,dtype=np.uint8)],[(0,0),(0,1)])
    if paths is not None:
        if paths.ndim!=2 or paths.shape[1]!=n or len(paths)==0:
            raise ValueError('Require a nonempty inner list at the configured information length')
        basis,leading=eliminate(paths^paths[0],range(n))
        other=np.array([j for j in range(n) if j not in leading],dtype=int)
        dual=np.eye(n,dtype=np.uint8)[other]
        dual[:,leading]^=basis[:len(leading),other].T
        crc=np.vstack((crc,np.c_[dual,(dual@paths[0])&1]))
    rows,last=eliminate(crc,range(n-1,-1,-1))
    if rows[len(last):,-1].any():
        return None
    return {j:(np.flatnonzero(rows[i,:j]),int(rows[i,-1])) for i,j in enumerate(last)}


def constrained(code,llr,rules,width):
    if rules is None:
        return np.empty((0,code.payload_bits),np.uint8),np.array([]),dict(branches=0,forced=0,pruned=0)
    index=np.full(code.n,-1,dtype=int)
    index[code.information]=np.arange(code.k)
    stats=Counter()

    def visit(alpha,metric,history,start):
        length=alpha.shape[1]
        if length==1:
            j=index[start]
            if j>=0 and j not in rules:
                both=metric[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))
                sel=np.argsort(both.ravel(),kind='stable')[:width]
                origin=sel//2
                bit=(sel%2).astype(np.uint8)
                history=history[origin].copy()
                history[:,j]=bit
                stats['branches']+=both.size
                stats['pruned']+=both.size-len(sel)
                return bit[:,None],both.ravel()[sel],origin,history
            if j<0:
                bit=np.zeros(len(metric),dtype=np.uint8)
            else:
                cols,rhs=rules[j]
                bit=np.bitwise_xor.reduce(history[:,cols],axis=1,initial=np.uint8(rhs))
                history[:,j]=bit
                stats['forced']+=len(bit)
            return bit[:,None],metric+np.logaddexp(0.,-(1.-2.*bit)*alpha[:,0]),np.arange(len(metric)),history
        half=length//2
        a,b=alpha[:,:half],alpha[:,half:]
        left,cost,origins,hist=visit(np.logaddexp(0.,a+b)-np.logaddexp(a,b),metric,history,start)
        right,end,parent,final=visit(b[origins]+(1.-2.*left)*a[origins],cost,hist,start+half)
        return np.c_[left[parent]^right,right],end,origins[parent],final

    encoded,metrics,_,data=visit(llr[None],np.zeros(1),np.zeros((1,code.k),np.uint8),0)
    payload=data[:,:code.payload_bits]
    if not np.array_equal(append_crc(payload,code.crc_bits),data) or not np.array_equal(code.encode(payload),encoded):
        raise RuntimeError('Causal affine SCL returned an invalid or misassociated message')
    for j,(cols,rhs) in rules.items():
        if not np.array_equal(data[:,j],np.bitwise_xor.reduce(data[:,cols],axis=1,initial=np.uint8(rhs))):
            raise RuntimeError('Returned leaf left the inferred section')
    order=np.argsort(metrics,kind='stable')
    return payload[order],metrics[order],dict(stats)


def query(s,p,llr,paths,with_hull):
    model=s.model
    t=time.perf_counter()
    rules=equations(model.code,paths if with_hull else None)
    setup=time.perf_counter()-t
    tic=time.perf_counter()
    payloads,metrics,stats=constrained(model.code,llr,rules,128)
    search=time.perf_counter()-tic
    tic=time.perf_counter()
    amp=model.amplitudes[p]
    signs=1.-2.*model.code.encode(payloads) if len(payloads) else np.empty((0,model.code.n))
    likelihood=np.einsum('ij,j->i',signs,llr)*.5
    log_norm=np.logaddexp(.5*llr,-.5*llr).sum()
    if not np.allclose(log_norm-likelihood,metrics,rtol=0.,atol=5e-10):
        raise RuntimeError('Path and physical scores disagree')
    ids=[model.word(p,v) for v in payloads]
    score=likelihood-amp@amp/(2*s.noise_var)-model.B*np.log(2.)
    best=int(np.argmax(score)) if len(score) else None
    accepted=[] if best is None or score[best]<=0 else [ids[best]]
    return dict(ids=ids,accepted=accepted,best=None if best is None else float(score[best]),rules_seconds=setup,
                search_seconds=search,score_seconds=time.perf_counter()-tic,dimension=None if rules is None else model.code.k-len(rules),
                first_forced=None if not rules else min(rules),stats=stats)
