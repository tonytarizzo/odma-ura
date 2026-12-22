"""Perturb the isolated polar calibration, keeping the initially selected tables fixed."""
from argparse import ArgumentParser

import numpy as np
from scipy.special import gammainc

import choose
from study57 import design, g
import risk


def bootstrap(base,plan,loads,draws=200,etas=choose.ETAS,targets=choose.TARGETS):
    m = base.service.m
    powers,peak,accept = g.load(base.payload,base.r,base.length,m,base.width)
    successes = (peak>=base.cutoff)&accept
    counts = np.random.default_rng(57021).binomial(peak.shape[1],successes.mean(1),(draws,len(powers)))
    z = risk.axis(base,loads)
    levels,where = np.unique(np.r_[base.allocation()[1],plan.allocation()[1]],return_inverse=True)
    w = np.zeros((len(levels),2))
    split = len(base.allocation()[0])
    for j,(ids,p) in enumerate([(where[:split],base),(where[split:],plan)]):
        np.add.at(w[:,j],ids,p.allocation()[0])
    # Average F_m(z L Q / 2p) over Q using a common log mesh for all powers.
    v = np.geomspace(1e-6,1000.,4096)
    table = np.array([gammainc(m+i,v) for i in range(3)])
    table[2] *= 1+1/m
    zx = np.log(z[:,None]*base.length/(2*levels))
    def scores(q):
        # Look up C,U,V on a one-dimensional z/p mesh before mixing the discrete energy levels.
        t = np.linspace(zx.min(),zx.max(),512)
        vals = np.exp(t[:,None])*q[None,:]
        values = np.array([np.interp(zx,t,np.interp(vals,v,row).mean(1))*levels**i for i,row in enumerate(table)])@w
        return risk.db(base,np.array([[risk.tolerance(base,z,values[:,:,i],loads,eta,targets) for eta in etas] for i in (0,1)]))
    raw = scores(g.quantiles((powers,peak,accept),base.cutoff))
    exact = choose.scores([base,plan],loads,targets,etas)
    if not np.allclose(raw,exact,atol=.01):
        raise ValueError(("Calibration lookup resolution",np.max(abs(raw-exact))))
    result = []
    for count in counts:
        data = powers,np.ones_like(peak)*base.cutoff,np.arange(peak.shape[1])[None,:]<count[:,None]
        trial = scores(g.quantiles(data,base.cutoff))
        result.append(trial[0]-trial[1])
    return np.array(result)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("services",nargs="+")
    parser.add_argument("--draws",type=int,default=200)
    args = parser.parse_args()
    for service in args.services:
        base = design(service,"rule")
        p,detail = choose.choose(base)
        change = bootstrap(base,p,detail["loads"],args.draws)
        worst = change.min(axis=(1,2,3))
        print(service,"worst savings quantiles",np.round(np.quantile(worst,[.025,.5,.975]),3),
              "fraction nonnegative",np.mean(worst>=0),flush=True)
