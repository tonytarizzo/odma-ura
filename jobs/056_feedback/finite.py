"""A finite-load miss bound for the unprojected threshold surrogate. The reuse of each draw across passes is explicit."""
from argparse import ArgumentParser

import numpy as np
from scipy.special import gammainc

import trials
import power


def laws(plan,eta,z,lam):
    """CDF of T and log MGF of received power times the indicator T<z."""
    g = power.g
    m = plan.service.m
    q = g.quantiles(g.load(plan.payload,plan.r,plan.length,m,plan.width),plan.cutoff)
    d = plan.service.n-plan.quiet
    scale = 2*m/(plan.length*q)+eta/d
    cdf,mgf = np.zeros(len(z)),np.zeros((len(lam),len(z)))
    for w,p in zip(*plan.allocation()):
        y = np.outer(z,m/(p*scale))
        c = gammainc(m,y).mean(1)
        cdf += w*c
        for i,r in enumerate(1-lam*p/m):
            if not 0<r<=1:
                raise ValueError("MGF argument out of range")
            mgf[i] += w*(1-c+gammainc(m,r*y).mean(1)/r**m)
    return cdf,np.log(mgf)


def bound(cdf,logmgf,z,lam,sites,k,n0,passes):
    """Minimize an unconditional union bound over descending paths, charging the true final mean count."""
    if not (np.isinf(z[-1]) and np.all(np.diff(z)>0) and n0>=0 and passes>=1 and k>0 and sites>0):
        raise ValueError("Require an ascending threshold grid ending at infinity")
    finite = z[:-1]
    # Each event depends on the same initial population. No independence between waves is assumed.
    cost = np.zeros((len(z),len(finite)))
    for rate,log_moment in zip(lam,logmgf):
        np.minimum(cost,k*log_moment[:,None]-rate*sites*(finite[None,:]-n0),out=cost)
    cost = np.exp(cost)
    cost[z[:,None]<=finite] = np.inf
    failure = cost[-1].copy()
    for _ in range(1,passes):
        best = np.minimum(failure,np.min(failure[:,None]+cost[:-1],axis=0))
        if np.array_equal(failure,best):
            break
        failure = best
    return min(1.,float(np.min(failure+cdf[:-1])))


def frontier(plan,eta,targets):
    z = np.r_[np.linspace(.006,.225,200),np.inf]
    lam = np.geomspace(.01,.95*plan.service.m/max(plan.allocation()[1]),32)
    cdf,mgf = laws(plan,eta,z,lam)
    sites = (plan.service.n-plan.quiet)/eta
    for k in (100,250,300,320):
        v,a = power.stall.ordered(plan,k,eta,frames=4096,project=False)
        b = power.thresholds(v,a,plan.passes)
        for goal in targets:
            low,high = 0.,z[-2]
            for _ in range(15):
                mid = (low+high)/2
                if bound(cdf,mgf,z,lam,sites,k,mid,plan.passes)<=goal:
                    low = mid
                else:
                    high = mid
            empirical = np.quantile(b,goal,method="lower")
            yield k,goal,[-10*np.log10(t*plan.service.bits) if t>0 else np.inf for t in (empirical,low)]


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--eta",type=float,default=.97)
    args = parser.parse_args()
    power.g.OUT = trials.OUT
    for arm in ("new","lp","pair","narrow18","equal"):
        plan = trials.design("anchor",arm)
        for k,target,energy in frontier(plan,args.eta,[.075,.015]):
            print(arm,k,target,"simulated / sufficient dB in the unprojected model",*np.round(energy,3),flush=True)
