"""Compare capacity and across-load regret on the finite-pass model before deploying one table."""
from dataclasses import replace
from itertools import product
from math import isfinite
import numpy as np

import grid58
import finite57 as f
import receiver57 as rx

ETAS = (.90,.94,.97)


def menu(key):
    base = f.prior.design(key,"rule")
    fixed = f.prior.design(key,"fixed")
    yield "fixed",fixed
    if key==(100,3200,4):
        yield "limited_old",rx.plan(key,"limited_old")
    for h in sorted({base.length,fixed.length}):
        p = replace(base,length=h,cutoff=f.g.gate(base.service.m,h))
        for name,design in f.menu(p):
            if design!=fixed:
                yield f"{h}-{name}",design
        for j,i in product((6,7,9,10,11,12),range(16,35,2)):
            weight,lo = j/16,i/40
            hi = (1-weight*lo)/(1-weight)
            if hi<=2.5 and hi*256/h<=3:
                yield f"{h}-{j}/16@{lo:g}",f.install(p,(weight,1-weight),(lo,hi))


def regret(scores):
    """Columns index paired load and nuisance cases, row zero is the fixed design."""
    if scores.ndim!=2 or np.isneginf(scores).any() or np.isnan(scores).any() or not np.isfinite(scores).all(axis=1).any():
        raise ValueError("No common finite candidate or invalid forecast")
    valid = np.isfinite(scores[0])
    if not valid.any():
        raise ValueError("Reference has no finite service points in this panel")
    loss = (scores[:,valid]-scores[0,valid]).max(axis=1)
    peak = scores.max(axis=1)
    gap = (scores-scores.min(axis=0)).max(axis=1)
    loss[~np.isfinite(peak)] = np.inf
    return peak,loss,gap


def choose(scores,*,slack=None):
    """Default to finite, non-regressing solutions where one exists. Otherwise disclose the conflict."""
    peak,loss,gap = regret(scores)
    if slack is None:
        valid = (loss<=0) if (loss<=0).any() else np.isfinite(peak)
        i = min(np.flatnonzero(valid), key=lambda j:(gap[j],peak[j],loss[j]))
    else:
        if not isfinite(slack) or slack<0:
            raise ValueError("Invalid tolerance above the best peak")
        i = min(np.flatnonzero(peak<=peak.min()+slack),key=lambda j:(loss[j],gap[j],peak[j]))
    return i,dict(worst_db=peak[i],fixed_loss=loss[i],regret=gap[i],min_loss=loss.min(),
                  fixed_feasible=bool(np.isfinite(peak[0])))


def forecast(key,loads,frames=256,seeds=(1,2)):
    if not loads or min(loads)<1 or max(loads)>320 or any(k!=int(k) for k in loads):
        raise ValueError("Choose integer loads between 1 and 320")
    choices = dict(menu(key))
    if any(f.limits(p,320,p.allowance)[0]>.02 for p in choices.values()):
        raise ValueError("False-return reserve exceeded")
    y = np.stack([[f.forecast(p,loads,ETAS,(.08,),frames,seed)[:,:,0] for seed in seeds] for p in choices.values()])
    return choices,y


if __name__=="__main__":
    from argparse import ArgumentParser
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--frames",type=int,default=256)
    args = cli.parse_args()
    for key in [(100,3200,4),(128,3200,8),(100,3200,8)]:
        loads = (10,50,100,150,200,250,300,320)
        options,y = forecast(key,loads,args.frames)
        for cap in (200,320):
            grid = y[..., :loads.index(cap)+1].reshape(len(options),-1)
            print(key,cap,"fixed",np.round(y[0,:,1,:loads.index(cap)+1].mean(0),2))
            for slack in (None,0,.1,.25,.5):
                i,d = choose(grid,slack=slack)
                print(slack,list(options)[i],{k:round(float(v),3) for k,v in d.items()},np.round(y[i,:,1,:loads.index(cap)+1].mean(0),2))
