"""Exactly sum a global repetition sign and a 64-chip constituent for every fitted-word alternative law."""
from collections import Counter
from functools import lru_cache
import math
import numpy as np
from scipy.special import logsumexp

from innovation_dual import logexpm1
from innovation_sector import PolarCode,binary,geometry,polar_transform


@lru_cache(maxsize=1)
def joined_geometry():
    project=geometry();code=PolarCode(87,512,16);u=np.zeros((2048,64),np.uint8)
    u[:,code.information[:11]-192]=binary(np.arange(2048),11)
    words=polar_transform(u);h=np.tile([0,1],2048);classes=[]
    for j,(which,signs) in enumerate(project.shortened):
        bits=2*h+np.repeat(words[:,j],2)
        distinct=[]
        for k in range(4):
            part=np.unique(which[bits==k])
            if len(part)!=1:raise RuntimeError('Column section has an extra dependence beyond a and h')
            distinct.append(part[0])
        if len(set(distinct))!=4:raise RuntimeError('Degenerate common-sector identification')
        classes.append(((1.-signs[distinct])/2.))
    assert (words[0]==0).all() and all(np.any((x[0]==0).all(axis=1)) for x in classes)
    return words.astype(float),classes


def nonzero_sum(local):
    """Accumulate a product of local (one plus tail) factors with its single zero atom removed."""
    acc=np.full(len(local),-np.inf)
    for s in local.T:acc=np.logaddexp(s,acc+np.logaddexp(0.,s))
    return acc


def joined_scores(tables,zero_tail,words):
    """Return unnormalized nonzero relative partition sums (in log) for repeat-only and whole constituent."""
    n=len(tables);nwords=len(words)
    # h=0 permits the zero vector; sum nonzero local contributions without subtracting nearly equal numbers.
    zero_repeat=nonzero_sum(np.logaddexp(zero_tail,tables[:,:,1]))
    repeat=np.logaddexp(zero_repeat,np.logaddexp(tables[:,:,2],tables[:,:,3]).sum(axis=1))
    all_sectors=np.empty((n,2,nwords))
    for h in (0,1):
        base=tables[:,:,2*h];d=tables[:,:,2*h+1]-base
        all_sectors[:,h]=base.sum(axis=1)[:,None]+d@words.T
    all_sectors[:,0,0]=nonzero_sum(zero_tail)
    joined=logsumexp(all_sectors.reshape(n,-1),axis=1)
    return repeat,joined


def occupied(s,bank,fit,raw):
    ids=sorted(fit);m=s.model;v=s.noise_var+(s.k-fit.total())/m.n
    words,classes=joined_geometry()
    ell=np.empty((len(ids),8,64))
    for k,w in enumerate(ids):
        ix,phi=bank.atoms[w];ell[k]=(2*(raw[ix]+phi)*phi/v).reshape(8,64)
    tables=np.empty((len(ids),64,4));tail=np.empty((len(ids),64))
    for j,data in enumerate(classes):
        local=-ell[:,:,j]@data.reshape(-1,8).T
        local=local.reshape(len(ids),4,data.shape[1]);tables[:,j]=logsumexp(local,axis=2)
        nz=data[0].any(axis=1);tail[:,j]=logsumexp(local[:,0,nz],axis=1)
    repeat,joined=joined_scores(tables,tail,words)
    out={}
    common=logexpm1(m.b*math.log(2.))+np.log([fit[w] for w in ids])
    for key,tot,R in [('repeat',repeat,256),('join',joined,203)]:
        values=common+tot-logexpm1(R*math.log(2.));k=int(np.argmax(values))
        out[key]=(ids[k],float(values[k]))
    return out


def finite():
    rng=np.random.default_rng(420313)
    # Three columns, one shared repetition, and a two-dimensional even-parity constituent.
    words=np.array([[0.,0,0],[0,1,1],[1,0,1],[1,1,0]])
    n=11;table=np.empty((n,3,4));tail=np.empty((n,3))
    # The third binary coordinate of each column is an independent nuisance sign.
    llr=rng.normal(size=(n,3,3))*2
    sums={key:[] for key in ['repeat','join']}
    for j in range(3):
        for h in (0,1):
            for bit in (0,1):
                table[:,j,2*h+bit]=-h*llr[:,j,0]-bit*llr[:,j,1]+np.logaddexp(0.,-llr[:,j,2])
        tail[:,j]=-llr[:,j,2]
    scored=joined_scores(table,tail,words)
    for h in (0,1):
        for a in binary(np.arange(8),3):
            for b in binary(np.arange(8),3):
                if not h and not a.any() and not b.any():continue
                x=-(h*llr[:,:,0]+a*llr[:,:,1]+b*llr[:,:,2]).sum(axis=1)
                sums['repeat'].append(x)
                if np.any(np.all(words==a,axis=1)):sums['join'].append(x)
    for scr,key in zip(scored,['repeat','join']):np.testing.assert_allclose(scr,logsumexp(sums[key],axis=0),atol=2e-14)
    w,col=joined_geometry();assert len(set(map(bytes,w.astype(np.uint8))))==2048
    assert all(len(set(part.reshape(-1,8).astype(np.uint8).tobytes()[i:i+8] for i in range(0,part.size,8)))==len(part)*part.shape[1]
               for part in col)
    return dict(finite_exact_excluded_partitions=22,joined_rank=203,repeat_rank=256,global_constituent_words=len(w))


if __name__=='__main__':print(finite())
