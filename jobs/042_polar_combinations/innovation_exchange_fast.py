"""Sparse 1-Lipschitz screening of the joint folded transfer score; selected pair is unchanged."""
from collections import Counter
import math
import numpy as np

from innovation_dual import logcosh
from innovation_exchange import column_sums


def select(m,r,atoms,fitted,v):
    fixed=np.asarray(m.keys,dtype=object)==0
    linear=m.positions.ravel()
    starts=np.empty(m.n+1,np.int64);starts[0]=0;starts[1:]=np.cumsum(np.bincount(linear,minlength=m.n))
    order=np.argsort(linear,kind='stable').astype(np.int32)
    field=m.amplitudes*r[m.positions]/v
    common=column_sums(field,fixed)-(m.amplitudes*m.amplitudes).sum(1)/(2*v)
    old={w:math.log(c)-(r[ix]@phi+.5*(phi@phi))/v for w,c in fitted.items() for ix,phi in [atoms[w]]}
    best=-np.inf;winner=None
    visited=full=live=0
    for w in sorted(fitted,key=lambda w:(-old[w],w)):
        ix,phi=atoms[w];p=m.split(w)[0]
        counts=starts[ix+1]-starts[ix];which=np.repeat(np.arange(len(ix)),counts)
        offs=starts[ix]+counts-np.cumsum(counts)
        flat=order[np.arange(int(counts.sum()))+offs[which]]
        q,ch=np.divmod(flat,field.shape[1])
        change=m.amplitudes[q,ch]*phi[which]/v;full+=len(q)
        bound=np.bincount(q,weights=np.abs(change),minlength=m.p)
        upper=common+old[w]+bound;upper[p]=-np.inf
        # The bound sums at most Nc terms. Keep every numerically ambiguous pair.
        guard=8*np.finfo(float).eps*m.code.n*(1.+np.abs(common)+abs(old[w])+bound)
        keep=upper>=best-guard;keep[p]=False
        if not keep.any():continue
        live+=int(keep.sum())
        chosen=keep[q];q=q[chosen];ch=ch[chosen];change=change[chosen];visited+=len(q)
        field0=field[q,ch]
        correction=logcosh(field0+change)-logcosh(field0)
        mask=fixed[ch];correction[mask]=change[mask]
        score=old[w]+common+np.bincount(q,weights=correction,minlength=m.p)
        score[~keep]=-np.inf;j=int(np.argmax(score));value=float(score[j])
        if value>best or (value==best and (w,j)<winner):best=value;winner=(w,j)
    return (*winner,best),dict(expensive=visited,all_overlaps=full,surviving_pairs=live,pairs=len(fitted)*(m.p-1))
