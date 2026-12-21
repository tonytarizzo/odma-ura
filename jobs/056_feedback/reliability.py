"""Allocate a false-fraction allowance inside a combined target without changing the tag length."""
from math import comb, floor

import numpy as np
import predict as g


def constants(plan,k):
    if not (0<=k<=g.CAP and (plan.j,plan.width)==(15,32) and 18<=plan.r<=24):
        raise ValueError("Use 15 placement bits and 18–24 check bits")
    # Review covers claimed placements, the terminal list only unclaimed placements.
    paths = plan.width*(plan.passes+1)+256
    alphabet = 1<<(plan.r-1)
    bad = g.exception(plan.j,k)
    repeated = comb(k,2)*paths/((1<<plan.j)*(alphabet-paths))
    return bad,alphabet-paths,repeated


def limits(plan,k,budget):
    """Ensemble bounds on mean false fraction and expected number of false copies."""
    bad,denom,multi = constants(plan,k)
    if not 0<budget<=plan.allowance<denom:
        raise ValueError("Invalid check budget")
    r = budget/denom
    fraction = bad+r+multi/65
    copies = (g.CAP*bad+r*(k+1)+multi)/(1-r)
    return fraction,min(g.CAP*fraction,copies)


def allowance(plan,target,share=.25):
    """Allocate a fraction of the target to false reports. Remaining miss target is a design aim."""
    bad,denom,multi = constants(plan,g.CAP)
    cap = min(plan.allowance,floor(denom*(target*share-bad-multi/65)))
    if not (0<target<1 and 0<share<1 and cap>=1):
        raise ValueError("Unsupported error allocation")
    return cap


def needed_bits(plan,target,share=.25):
    """Smallest tag length on this design family that permits the original check budget."""
    from dataclasses import replace
    for r in range(18,25):
        p = replace(plan,r=r)
        if limits(p,g.CAP,p.allowance)[0]<=target*share:
            return r
    raise ValueError("Tag table exhausted")


def readout(rows):
    for key in sorted(set((r["service"],r["db"],r["arm"]) for r in rows)):
        group = [r for r in rows if (r["service"],r["db"],r["arm"])==key]
        spent = np.array([r["spent"] for r in group])
        print(*key,len(group),"combined %, false %, exhausted, median/max work",*np.round(
            [100*np.mean([r["combined"] for r in group]),100*np.mean([r["false"]/max(1,len(r["action"])) for r in group]),
             sum(r["exhausted"] for r in group),np.median(spent),spent.max()],3))
