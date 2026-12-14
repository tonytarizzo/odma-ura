"""Incrementally recompute held-out soft nuisance evidence at the signed residual."""
import numpy as np
from scipy.special import expit


class Incidences:
    def __init__(self,pos,n):
        flat=pos.ravel()
        self.order=np.argsort(flat,kind='stable').astype(np.int32)
        self.ptr=np.concatenate(([0],np.cumsum(np.bincount(flat,minlength=n))))

    def gather(self,resources):
        count=self.ptr[resources+1]-self.ptr[resources]
        end=np.cumsum(count);starts=end-count
        idx=np.arange(end[-1])+np.repeat(self.ptr[resources]-starts,count)
        return self.order[idx],count,starts


class LiveMoments:
    def __init__(self, pos, amp, constant, n, raw, noise, h, index, *, temperature=None):
        self.pos,self.amp,self.fixed=pos,amp,constant
        self.raw,self.noise,self.h=raw,noise,h
        self.P,self.Nc=pos.shape
        self.index=index
        self.temp=noise+(h-1)/n if temperature is None else temperature
        self.known=set();self.mask=np.zeros(self.P,dtype=bool)
        self.known_mean=np.zeros(n);self.known_energy=np.zeros(n)
        self.score=np.empty((self.P,8));self.offset=np.zeros(8)
        for lo in range(0,self.P,128):
            hi=min(self.P,lo+128);at=pos[lo:hi];a=amp[lo:hi]
            f=a*raw[at]/self.temp
            terms=np.logaddexp(f,-f)-np.log(2.)
            terms[:,constant]=f[:,constant];terms-=a*a/(2*self.temp)
            full=terms.sum(axis=1)
            for g in range(8):self.score[lo:hi,g]=full-np.sum(terms,axis=1,where=at%8==g)
        self.fit()

    def fit(self):
        target=-self.P*np.expm1(self.h*np.log1p(-1/self.P))
        # A warm, safeguarded Newton solve of the same held-out occupancy moment equations.
        lo=-np.max(self.score,axis=0)-60.;hi=-np.min(self.score,axis=0)+60.
        x=np.clip(self.offset,lo,hi)
        for _ in range(64):
            pi=expit(self.score+x)
            err=pi.sum(axis=0)-target
            if np.max(np.abs(err))<1e-9:break
            active=np.abs(err)>=1e-9
            lo=np.where(active&(err<0),x,lo);hi=np.where(active&(err>=0),x,hi)
            slope=(pi*(1-pi)).sum(axis=0)
            nxt=x-np.divide(err,slope,out=np.zeros_like(err),where=slope>0)
            nxt=np.where((slope>0)&(nxt>lo)&(nxt<hi),nxt,(lo+hi)*.5)
            x=np.where(active,nxt,x)
        else:raise ArithmeticError('Live held-out activity offset failed to converge')
        self.pi,self.offset=pi,x
        self.sums=pi[~self.mask].sum(axis=0)

    def cancel(self,p,x):
        resources=self.pos[p]; self.h-=1
        if p not in self.known:
            self.known.add(p);self.mask[p]=True
            self.known_energy[resources]+=self.amp[p]**2
            self.known_mean[resources]+=self.amp[p]*self.fixed
        if self.h<=1:
            self.raw[resources]-=x
            return
        entries,count,_=self.index.gather(resources);q=entries//self.Nc;j=entries%self.Nc
        a=self.amp[q,j];fold=np.repeat(resources%8,count)
        f=a*np.repeat(self.raw[resources],count)/self.temp
        delta=-a*np.repeat(x,count)/self.temp
        fs=f+delta
        diff=np.logaddexp(fs,-fs)-np.logaddexp(f,-f)
        diff=np.where(self.fixed[j],delta,diff)
        changes=np.bincount(8*q+fold,weights=diff,minlength=8*self.P).reshape(self.P,8)
        self.score+=changes.sum(axis=1)[:,None]-changes
        self.raw[resources]-=x
        self.fit()

    def llr(self,p):
        at,a=self.pos[p],self.amp[p]
        if self.h==1:return 2*a*self.raw[at]/self.noise
        entries,count,starts=self.index.gather(at)
        q,j=entries//self.Nc,entries%self.Nc
        arr=self.amp[q,j];g=at%8
        weights=self.pi[q,np.repeat(g,count)]*(~self.mask[q])
        energy=np.add.reduceat(weights*arr**2,starts);mean=np.add.reduceat(weights*arr*self.fixed[j],starts)
        extra=int(p not in self.known);locked=len(self.known)+extra
        tagged=self.pi[p,g]*extra
        scale=(1-locked/self.P)/(self.sums[g]-tagged) if locked<self.P else 0.
        second=(self.known_energy[at]+extra*a**2)/self.P+scale*(energy-tagged*a**2)
        avg=(self.known_mean[at]+extra*a*self.fixed)/self.P+scale*(mean-tagged*a*self.fixed)
        variance=self.noise+(self.h-1)*(second-avg**2)
        if np.any(variance<self.noise-1e-13):raise ArithmeticError('Invalid dynamically updated tagged power')
        return 2*a*(self.raw[at]-(self.h-1)*avg)/variance
