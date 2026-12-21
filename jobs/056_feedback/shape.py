"""Keep the mean and variance of the public energy table, change only its upper tail."""
from dataclasses import replace

import numpy as np


def match(plan,q):
    size = 1<<plan.j
    count = round(q*size)
    if not (0<count<size and q==count/size):
        raise ValueError("Class probability must be realizable by the placement table")
    weights,powers = plan.allocation()
    var = weights@(powers-1)**2
    lo = 1-np.sqrt(var*q/(1-q))
    hi = 1+np.sqrt(var*(1-q)/q)
    return replace(plan,spread=0.,mix=((size-count,lo),(count,hi)))


if __name__=="__main__":
    import trials
    import power
    import json
    power.g.OUT = trials.OUT
    p = trials.design("anchor","final")
    reference = json.loads((trials.OUT/"fit-anchor.json").read_text())
    for eta in (.97,reference["forecasts"][1][0]):
        for q in (None,1/16,1/8,3/16,1/4,3/8,1/2):
            plan = match(p,q) if q else p
            e = trials.s.energy(plan)
            values = [power.forecast(plan,k,eta,1024)["0.1"] for k in (100,250,300,320)]
            print(round(eta,3),q,np.round([e.min(),e.max(),e.var(),*np.max(np.asarray(values,float),axis=1)],4),flush=True)
