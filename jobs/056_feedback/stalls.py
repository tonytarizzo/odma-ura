"""Can 054's opening predict 056 stalls? Fit thresholds strictly on the earlier receiver archive."""
from itertools import groupby
from functools import lru_cache
import json

import numpy as np
from scipy.stats import rankdata

from trials import ROOT,OUT,read,design


@lru_cache
def population(arm):
    import allocation
    allocation.power.g.OUT = OUT
    plan = design("anchor",arm)
    weights,powers = plan.allocation()
    z = np.linspace(0,.32,1601)
    prob,energy = allocation.curves(plan,powers,z)
    return z,prob@weights,energy@weights


def slack(arm,raw,variance,opened,second):
    """Predict the margin to passing half recovered. Only 8-antenna design and early receiver observables enter."""
    z,c,u = population(arm)
    s1,s2 = np.interp(1-np.array([opened,opened+second])/max(1.,raw),c,z)
    mid = np.interp(.5,c,z)
    if s2<=mid:
        return mid-s2+mid
    noise = 2*variance
    beta = max(0.,s2-noise)/np.interp(s1,z,u)
    x = np.r_[mid,z[(z>mid)&(z<s2)],s2]
    return np.min(x-noise-beta*np.interp(x,z,u))


def reference():
    for i in range(32):
        path, = (ROOT/"results/dec54_fading/cluster").glob(f"*/{5970801+i}.json")
        yield from (r for r in json.loads(path.read_text())["rows"] if r["arm"] in ("final","equal"))


def features(rows):
    # Use reported additions in the first two passes, including any retry within pass two.
    raw = np.maximum(1.,[r["raw"] for r in rows])
    opened = np.array([r["rounds"][0][1] for r in rows])
    second = np.array([r["rounds"][1][1] if r["rounds"][0][1] and len(r["rounds"])>1 else 0 for r in rows])
    margin = [slack(r["arm"],count,r["vhat"],a,b) for r,count,a,b in zip(rows,raw,opened,second)]
    return np.stack((opened/raw,(opened+second)/raw,second/raw,margin),1)


def auc(score,fail):
    bad,good = fail.sum(),(~fail).sum()
    if not bad*good:
        return np.nan
    return (rankdata(score)[~fail].sum()-good*(good+1)/2)/(bad*good)


def choose(x,y):
    grid = np.unique(x)
    alarm = x[:,None]<=grid
    loss = ((~alarm[y]).mean(0)+alarm[~y].mean(0))/2
    return grid[loss.argmin()]


def evaluate(rows,cuts):
    x = features(rows)
    y = np.array([r["miss"]*2>=r["k"] for r in rows])
    signal = x<=cuts
    return len(rows),int(y.sum()),np.round([auc(a,y) for a in x.T],3),signal[y].sum(0),signal[~y].sum(0)


def conditional(rows):
    """Separate the failure prevalence from the outcomes on ordinary draws."""
    key = lambda r:(r["db"],r["arm"])
    for (db,arm),items in groupby(sorted(rows,key=key),key):
        sub = list(items)
        y = np.array([r["miss"]*2>=r["k"] for r in sub])
        e = np.array([r["combined"] for r in sub])
        print(db,arm,len(sub),"severe",y.sum(),"ordinary / severe contribution / total %",*np.round(
              [100*e[~y].mean(),100*e[y].sum()/len(e),100*e.mean()],3),"AUC",np.round([auc(a,y) for a in features(sub).T],3))


if __name__=="__main__":
    old = list(reference())
    severe = np.array([2*r["miss"]>=r["k"] for r in old])
    cut = np.array([choose(a,severe) for a in features(old).T])
    print("thresholds",cut)
    print("frames, severe, AUC, true alarms, false alarms")
    print("calibration",evaluate(old,cut))
    rows = read("tails")
    print("test",evaluate(rows,cut))
    conditional(rows)
    for name in ("confirm8","pair8","lp320"):
        items = [r for r in read(name) if r["arm"]!="final"]
        print(name,evaluate(items,cut))
