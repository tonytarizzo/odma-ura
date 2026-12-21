"""All noise thresholds of a finite-pass cancellation model, using one ordered scan per pass."""
import argparse
from dataclasses import replace
import json

import numpy as np

from trials import OUT,design
import predict as g
import reliability
import stall54 as stall


def thresholds(v,total,passes):
    """Column j gives the largest noise with at most j surviving packets. Index j starts at zero."""
    n,k = v.shape
    if total.shape!=v.shape or passes<1 or np.any(np.diff(v)<0) or np.any(np.diff(total)<0) or np.any(total<0):
        raise ValueError("Sorted strengths and cumulative interference required")
    prev = np.full((n,k+1),-np.inf)
    prev[:,-1] = np.inf
    energy = np.column_stack((np.zeros(n),total))
    idx = np.arange(n)[:,None]
    for _ in range(passes):
        # For each goal j the two constraints cross at the first m with B_m+A_m >= v_{j+1}.
        at = np.stack([row.searchsorted(x) for row,x in zip(prev+energy,v)])
        left = prev[idx,np.maximum(0,at-1)]
        nxt = np.maximum(np.maximum(prev[:,:-1],left),v-energy[idx,at])
        if np.array_equal(prev[:,:-1],nxt):
            break
        prev[:,:-1] = nxt
    return prev[:,:-1].copy()


def forecast(plan,k,eta,frames):
    v,total = stall.ordered(plan,k,eta,frames,coherent=.5)
    b = thresholds(v,total,plan.passes)
    def db(noise):
        return -10*np.log10(plan.service.bits*noise) if noise>0 else None
    result = {}
    for target in (.10,.02):
        cap = reliability.allowance(plan,target)
        allowance = target-reliability.limits(plan,k,cap)[0]-g.collisions(plan.j,k)
        if allowance<=0:
            raise ValueError("No remaining miss budget")
        mean = np.quantile(b,allowance,method="lower")
        tail = np.quantile(b[:,(k-1)//2],target/2,method="lower")
        result[str(target)] = [db(mean),db(tail)]
    return result


def menu(p):
    for spread in (0.,.25,.375,.5,.625,.75,1.,1.25,1.5,2.):
        yield str(spread),replace(p,spread=spread)
    for q in (1/16,1/8,1/4):
        for peak in (1.4,1.7,2.):
            n = 1<<p.j
            mix = ((n-int(n*q),(1-q*peak)/(1-q)),(int(n*q),peak))
            yield f"{q:g}x{peak:g}",replace(p,spread=0.,mix=mix)


def select(rows):
    for target in ("0.1","0.02"):
        values = np.array([row[target] for row in rows.values()],float)
        matrix = np.where(np.isnan(values),np.inf,values).max(axis=2)
        best = matrix.min(axis=0)
        if not np.isfinite(best).all():
            print("No common design",target)
            continue
        regret = matrix-best
        risk = regret.max(1)+.25*regret.mean(1)
        names = list(rows)
        print("target",target,"loads",g.LOADS,"best",np.round(best,2))
        for i in dict.fromkeys([*np.argsort(risk)[:4],names.index("0.0"),names.index("0.75")]):
            print(names[i],round(risk[i],3),np.round(matrix[i],2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("services",nargs="+")
    parser.add_argument("--frames",type=int,default=512)
    parser.add_argument("--eta",type=float,default=.97)
    parser.add_argument("--read",action="store_true")
    args = parser.parse_args()
    g.OUT = OUT
    for name in args.services:
        path = OUT/f"risk-{name}-{args.eta}-{args.frames}.json"
        if not args.read:
            OUT.mkdir(parents=True,exist_ok=True)
            rows = {}
            for label,p in menu(design(name,"final")):
                values = [forecast(p,k,args.eta,args.frames) for k in g.LOADS]
                rows[label] = {t:[v[t] for v in values] for t in values[0]}
            path.write_text(json.dumps(rows,allow_nan=False))
        print(name,args.eta,args.frames,flush=True)
        select(json.loads(path.read_text()))
