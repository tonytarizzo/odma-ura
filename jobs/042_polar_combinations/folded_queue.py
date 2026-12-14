"""Sparse changes in the folded Gaussian observation likelihood on all candidate placements."""
import copy

import numpy as np
from scipy.sparse import csr_matrix

from native_model import conditional_update
from queue42 import MagnitudeQueue


class FoldedQueue(MagnitudeQueue):
    def __init__(self, pos, n):
        p,width=pos.shape
        ptr=np.arange(p+1,dtype=np.int32)*width
        chip=np.tile(np.arange(width,dtype=np.int16),p)
        self.inverse=csr_matrix((chip,pos.ravel().astype(np.int32,copy=False),ptr),shape=(p,n)).tocsc()

    def set_moments(self, moments):
        # The map rebuild overwrites these two resource sums; the original pi and its sums get replaced.
        self.frozen=copy.copy(moments)
        self.frozen.mean=moments.mean.copy()
        self.frozen.energy=moments.energy.copy()
        self.score=conditional_update(moments)
        self.visited=np.zeros(len(moments.pos),bool)

    def replace(self, at, old, new):
        m=self.frozen;ptr=self.inverse.indptr
        lengths=ptr[at+1]-ptr[at]; ends=np.cumsum(lengths)
        look=np.arange(ends[-1])+np.repeat(ptr[at]-(ends-lengths),lengths)
        q=self.inverse.indices[look]; j=self.inverse.data[look]
        ri=np.repeat(np.arange(len(at)),lengths); i=at[ri];g=i%8;a=m.amp[q,j]
        deterministic=m.constant[j]
        w=m.pi[q,g];other=(1-1/m.P)/(m.sums[g]-w);own=1/m.P-other*w
        mean=other*m.mean[i]+own*a*deterministic
        v=m.noise+(m.h-1)*(other*m.energy[i]+own*a*a-mean*mean)
        if np.any(v<m.noise-1e-13):
            raise ArithmeticError("Negative nuisance variance in queue")
        t=a*(old[ri]-(m.h-1)*mean)/v
        u=t+a*(new[ri]-old[ri])/v
        delta=np.where(deterministic,u-t,np.logaddexp(u,-u)-np.logaddexp(t,-t))
        self.score+=np.bincount(q,weights=delta,minlength=len(self.score))
