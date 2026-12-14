"""Held-resource pattern evidence and per-chip interference moments for native SCL."""
import numpy as np
from scipy.special import expit


class HeldChip:
    def __init__(self,pos,amp,constant,n,raw,noise,h,uniform=False):
        self.pos,self.amp,self.constant,self.n=pos,amp,constant,n
        self.h,self.noise,self.raw=h,noise,raw
        P,N=pos.shape
        self.P=P
        if not np.any(~constant) or h<2 or P<2:
            raise ValueError('Require a multichip code and positive remaining interference')
        group=pos%8
        priorvar=noise+(h-1)/n
        if uniform:
            pi=np.ones((P,8))
        else:
            field=amp*raw[pos]/priorvar
            terms=np.logaddexp(field,-field)-np.log(2.)
            terms[:,constant]=field[:,constant]
            terms-=amp**2/(2*priorvar)
            full=terms.sum(axis=1)
            expected=-P*np.expm1(h*np.log1p(-1/P))
            pi=np.empty((P,8))
            for g in range(8):
                score=full-np.sum(terms,axis=1,where=group==g)
                lo,hi=-np.max(score)-60.,-np.min(score)+60.
                for _ in range(50):
                    mid=(lo+hi)*.5
                    if expit(score+mid).sum()<expected: lo=mid
                    else: hi=mid
                pi[:,g]=expit(score+(lo+hi)*.5)
                if abs(pi[:,g].sum()-expected)>1e-7:
                    raise ArithmeticError('Activity mean mismatch')
        self.pi=pi
        self.sums=pi.sum(axis=0)
        occupied=pi[np.arange(P)[:,None],group]
        self.energy=np.bincount(pos.ravel(),weights=(occupied*amp**2).ravel(),minlength=n)
        self.mean=np.bincount(pos[:,constant].ravel(),weights=(occupied[:,constant]*amp[:,constant]).ravel(),minlength=n)

    def llr(self,p):
        pos,a=self.pos[p],self.amp[p]
        g=pos%8
        weight=self.pi[p,g]
        other=(1-1/self.P)/(self.sums[g]-weight)
        own=1/self.P-other*weight
        expectation=other*self.mean[pos]+own*a*self.constant
        second=other*self.energy[pos]+own*a*a
        variance=self.noise+(self.h-1)*(second-expectation**2)
        if (variance<self.noise-1e-13).any():
            raise ArithmeticError('Invalid tagged variance')
        return 2*a*(self.raw[pos]-(self.h-1)*expectation)/variance
