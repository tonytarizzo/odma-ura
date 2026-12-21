"""Optimize a public distribution in an infinite-population cancellation surrogate. No operating-frame data."""
from argparse import ArgumentParser
from dataclasses import replace

import numpy as np
from scipy.optimize import linprog
from scipy.special import gammainc

import trials
import power


def curves(plan,levels,z):
    g = power.g
    m = plan.service.m
    q = g.quantiles(g.load(plan.payload,plan.r,plan.length,m,plan.width),plan.cutoff)
    # Unit-mean Gamma(m,m). Truncating the first moment raises the shape by one.
    count,energy = np.empty((2,len(z),len(levels)))
    for j,p in enumerate(levels):
        x = np.outer(z,q)*plan.length/(2*p)
        count[:,j] = gammainc(m,x).mean(axis=1)
        energy[:,j] = p*gammainc(m+1,x).mean(axis=1)
    return count,energy


def solve(levels,z,count,energy,beta,epsilon,base,*,upper=False):
    """Maximize common noise multiplier. At each possible final cutoff separate violated envelopes."""
    size = len(levels)
    equality = np.zeros((2,size+1))
    equality[:,:size] = [np.ones(size),levels]
    best = 0.
    winner = None
    for i in np.flatnonzero(count.min(axis=1)<=epsilon):
        if z[i+1]<=best*max(base):
            continue
        start = i+int(upper)
        mass = energy[i+1:] if upper else np.vstack((energy[i+1:],levels))
        nodes = z[start:]
        # First impose the miss constraint and the leftmost noise constraint for each load.
        a = [np.r_[count[i],0.]]+[np.r_[b*mass[0],x] for b,x in zip(beta,base)]
        rhs = [epsilon]+[nodes[0]]*len(beta)
        while True:
            res = linprog(np.r_[np.zeros(size),-1.],a,rhs,equality,[1.,1.],method="highs")
            if res.status==2:
                break
            if not res.success:
                raise RuntimeError(res.message)
            w,ratio = res.x[:-1],res.x[-1]
            if ratio<=best:
                break
            gap = nodes[None,:]-beta[:,None]*(mass@w)[None,:]-ratio*base[:,None]
            if gap.min()>=-2e-7:
                winner = w,i
                best = ratio
                break
            for k in np.flatnonzero(gap.min(1)<-2e-7):
                j = gap[k].argmin()
                a.append(np.r_[beta[k]*mass[j],base[k]])
                rhs.append(nodes[j])
    if winner is None:
        raise ValueError("No positive noise level feasible on this grid")
    return best,*winner


def install(plan,w,levels):
    ranks = np.rint(np.r_[0.,w.cumsum()]*(1<<plan.j)).astype(int)
    mix = tuple((int(n),float(p)) for n,p in zip(np.diff(ranks),levels) if n)
    return replace(plan,spread=0.,mix=mix)


def optimize(plan,target,eta,spacing,peak):
    levels = np.arange(12,round(peak*20)+1)/20.
    z = np.arange(0.,.25,spacing)
    count,energy = curves(plan,levels,z)
    beta = eta*(np.array(power.g.LOADS)-1)/(plan.service.n-plan.quiet)
    miss = target-min(.02,target/4)-power.g.collisions(plan.j,max(power.g.LOADS))
    if count[-1].min()<=miss or np.any(z[-1]-beta<=0):
        raise ValueError("Extend the noise grid")
    # Use an upper envelope of the optimal single-load noise allowances to define regret.
    base = np.array([solve(levels,z,count,energy,np.array([b]),miss,np.ones(1),upper=True)[0] for b in beta])
    lower,w,i = solve(levels,z,count,energy,beta,miss,base)
    upper,_,_ = solve(levels,z,count,energy,beta,miss,base,upper=True)
    p = install(plan,w,levels)
    print("target, eta, cutoff",target,eta,z[i],"max-min noise ratio",np.round([lower,upper],4),
          "single-load lower dB estimates",np.round(-10*np.log10(plan.service.bits*base),3))
    print("table",p.mix)
    for label,c in (("optimized",p),("original",plan)):
        values = [power.forecast(c,k,eta,1024)[str(target)] for k in (100,250,300,320)]
        print(label,"finite proxy",np.round(np.asarray(values,float).max(1),3))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--target",type=float,default=.10)
    parser.add_argument("--eta",type=float,default=.97)
    parser.add_argument("--spacing",type=float,default=.0005)
    parser.add_argument("--peak",type=float,default=2.)
    args = parser.parse_args()
    power.g.OUT = trials.OUT
    optimize(trials.design("anchor","new_tight" if args.target==.02 else "new"),**vars(args))
