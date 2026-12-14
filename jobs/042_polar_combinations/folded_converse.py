"""Binned entropy and Rényi converses for the magnitude-only collision experiment."""
import numpy as np
from scipy.special import expit,ndtr,xlogy

from frames import OUT,frame,write


def bin_law(amplitude,variance,bins=2048):
    s=2*amplitude/np.sqrt(variance)
    z=np.linspace(0.,10.,bins+1)[None,:]
    ratio_log=np.logaddexp(s[:,None]*z,-s[:,None]*z)-np.log(2.)-s[:,None]**2/2
    c0=ndtr(z-s[:,None])+ndtr(z+s[:,None])-1
    c1=np.broadcast_to(2*ndtr(z)-1,c0.shape)
    masses=[np.diff(np.column_stack([c,np.ones(len(s))]),axis=1) for c in (c0,c1)]
    if min(x.min() for x in masses)<-2e-14:raise ArithmeticError("Nonmonotone folded Gaussian CDF")
    return ratio_log,masses


def entropy_bits(p):
    return -(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2.)


def bound_table(a,variance,alpha_order=(1.1,1.2,1.3,1.5,2.)):
    t,(w0,w1)=bin_law(a,variance)
    entropy=entropy_bits(expit(t))
    lo=np.column_stack((np.minimum(entropy[:,:-1],entropy[:,1:]),np.zeros(len(a))))
    hi=np.column_stack((np.where((t[:,:-1]<=0)&(t[:,1:]>=0),1.,np.maximum(entropy[:,:-1],entropy[:,1:])),
                        np.ones(len(a))))
    lower_I=1.-np.sum(.5*(w0+w1)*hi,axis=1)
    upper_I=1.-np.sum(.5*(w0+w1)*lo,axis=1)
    ratio=np.exp(t)
    upper=np.column_stack((ratio[:,1:],np.full(len(a),np.inf)))
    # W0/Q increases with magnitude, W1/Q decreases. Use the corresponding end of each bin.
    def moments(weight,order):
        weight=weight[:,None]
        r0=1./(weight+(1-weight)/upper)
        r1=1./(weight*ratio+1-weight)
        return np.sum(w0*r0**(order-1),axis=1),np.sum(w1*r1**(order-1),axis=1)
    radius={}
    for order in alpha_order:
        left=np.full(len(a),.15);right=np.full(len(a),.85)
        for _ in range(22):
            mid=(left+right)*.5;m0,m1=moments(mid,order)
            left=np.where(m0>m1,mid,left);right=np.where(m0>m1,right,mid)
        m0,m1=moments((left+right)/2,order)
        radius[str(order)]=np.log2(np.maximum(m0,m1))/(order-1)
    return lower_I,upper_I,radius


def toy():
    # Four independent discrete uses of a binary channel, a correlated 3-bit code, all 16 observations.
    import itertools
    W=np.array([[.7,.3],[.2,.8]])
    code=[z+(z[0]^z[1]^z[2],) for z in itertools.product(range(2),repeat=3)]
    obs=list(itertools.product(range(2),repeat=4));prob=np.array([[np.prod(W[w,y]) for y in obs] for w in map(np.array,code)])
    for order in (1.1,1.5,2.):
        q=W.mean(0);R=4*np.log2(np.sum(W*(W/q)**(order-1),axis=1).max())/(order-1)
        for L in (1,2,4):
            actual=np.sort(prob,axis=0)[-L:].sum()/8
            upper=2**(-(order-1)/order*(3-np.log2(L)-R))
            assert actual<=upper+1e-14


def run(seed):
    ref,_,_=frame(seed);m=ref.model;nonconstant=np.asarray(m.keys,dtype=object)!=0
    grid=np.linspace(m.amplitudes.min(),m.amplitudes.max(),129)
    il,iu,radius=bound_table(grid,ref.noise_var)
    info_upper=0.;renyi={k:0. for k in radius}
    for start in range(0,m.p,128):
        ix=np.searchsorted(grid,m.amplitudes[start:start+128,nonconstant],side='left').clip(0,len(grid)-1)
        info_upper=max(info_upper,float(iu[ix].sum(1).max()))
        for k,v in radius.items():renyi[k]=max(renyi[k],float(v[ix].sum(1).max()))
    bounds={L:{k:max(0.,1-2**(-(float(k)-1)/float(k)*(m.b-np.log2(L)-R))) for k,R in renyi.items()} for L in (1,8,128,4096)}
    return dict(seed=seed,max_I_bits=info_upper,fano=max(0.,(m.b-info_upper-1)/m.b),renyi_upper_bits=renyi,
                lower_list_error={L:max(ds.values()) for L,ds in bounds.items()},per_order=bounds)


if __name__=='__main__':
    toy();rows=[run(x) for x in (973002,973008,973055)]
    write(OUT/'collision'/'binned_converse.json',rows)
    for row in rows:print(row['seed'],row['max_I_bits'],row['fano'],row['lower_list_error'],flush=True)
