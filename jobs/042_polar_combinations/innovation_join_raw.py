"""Normalized raw placement evidence under a shared constituent, using small batched dense sums."""
from collections import Counter
import hashlib
import math
import numpy as np
from scipy.special import logsumexp

from innovation_dual import cavity_query,score_fields,components
from innovation_join import joined_geometry


def evidence(fields):
    words,classes=joined_geometry();vals=np.empty((len(fields),64,4));sl=fields.reshape(len(fields),8,64)
    for j,data in enumerate(classes):
        signs=1.-2*data
        local=(sl[:,:,j]@signs.reshape(-1,8).T).reshape(len(fields),4,data.shape[1])
        vals[:,j]=logsumexp(local,axis=2)-math.log(data.shape[1])
    local=logsumexp(vals,axis=2).sum(axis=1)-64*math.log(4.)
    halves=np.empty((len(fields),2));total=np.empty((len(fields),2))
    for h in (0,1):
        a=vals[:,:,2*h];b=vals[:,:,2*h+1]
        halves[:,h]=np.logaddexp(a,b).sum(1)-64*math.log(2.)
        ll=a.sum(1)[:,None]+(b-a)@words.T
        total[:,h]=logsumexp(ll,axis=1)-math.log(len(words))
    return local,logsumexp(halves,axis=1)-math.log(2.),logsumexp(total,axis=1)-math.log(2.)


def select(s,fit,r,previous):
    m=s.model;v=s.noise_var+max(0,s.k-fit.total()-1)/m.n;all_scores=np.empty((3,m.p))
    for start in range(0,m.p,128):
        sl=slice(start,min(start+128,m.p));a=m.amplitudes[sl];y=r[m.positions[sl]]
        components=evidence(a*y/v)
        energy=(a*a).sum(1)/(2*v);all_scores[:,sl]=np.array(components)-energy
    for prev in previous:
        p=prev['pattern'];llr,_=cavity_query(s,fit,r,p)
        if hashlib.sha256(llr.tobytes()).hexdigest()==prev['llr_sha256']:all_scores[:,p]=-np.inf
    return np.argmax(all_scores,axis=1).tolist(),np.max(all_scores,axis=1).tolist()


def finite():
    rng=np.random.default_rng(42599)
    from innovation_sector import geometry
    from framework.polar_tractable import integer
    from baselines.polar import PolarCode
    m=PolarCode(87,512,16);keys=tuple(integer(k) for k in m.encode(np.eye(87,dtype=np.uint8)).T)
    fields=rng.normal(size=(4,512));ind,dual=score_fields(fields,components(keys))
    block,repeat,full=evidence(fields);np.testing.assert_allclose(dual,block,atol=1e-11)
    for t,f in enumerate(fields):
        # Independently sum the 4096 actual prefix sectors of the ordinary shortened-column projection.
        _,_,short=geometry().score(f*2)
        np.testing.assert_allclose(logsumexp(short)-12*math.log(2.),full[t],atol=1e-11)
        # At fixed repetition, averaging each column's 11-dimensional forms independently gives repeat-only.
        cc=[]
        for h in [0,1]:
            terms=[]
            for j,(which,signs) in enumerate(geometry().shortened):
                t0=f.reshape(8,64)[:,j]
                loc=logsumexp(signs@t0,axis=1)-math.log(signs.shape[1])
                terms.append(logsumexp(loc[which[h::2]])-11*math.log(2.))
            cc.append(sum(terms))
        np.testing.assert_allclose(logsumexp(cc)-math.log(2.),repeat[t],atol=1e-11)
    return dict(cross_checked_complete_partitions=12,ranks=[319,256,203])


if __name__=='__main__':print(finite())
