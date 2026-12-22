"""Can another allocation improve on the two-level search? A local check, with no additional transmitted data."""
from argparse import ArgumentParser

import numpy as np
from scipy.optimize import linprog

import choose
import risk
from study57 import design, g


def improve(base,initial,loads=g.LOADS,etas=choose.ETAS,targets=choose.TARGETS,steps=10):
    # Transfers of probability mass must preserve both the label count and mean energy.
    start,energy = initial.allocation()
    levels = np.unique(np.r_[energy,np.arange(14,1+min(100,120*base.length//256))/40])
    weights = np.zeros(len(levels))
    np.add.at(weights,np.searchsorted(levels,energy),start)
    z = risk.axis(base,loads)
    table = risk.atoms(base,z,levels)
    incumbent = choose.scores([base],loads,targets,etas).ravel()

    def gains(values):
        noise = [risk.tolerance(base,z,values,loads,e,targets) for e in etas]
        return incumbent-risk.db(base,np.asarray(noise)).ravel()

    def objective(score):
        return score.min()+.25*score.mean() if score.min()>=-1.e-9 else -np.inf

    for _ in range(steps):
        current = table@weights
        score = gains(current)
        if not np.isfinite(score).all() or score.min()<-1.e-9:
            raise ValueError("Start with a feasible incumbent")
        # Linearize every condition. The max-min program proposes a direction, never the final forecast.
        eps = 1e-4
        slope = np.stack([(gains(current+eps*(v-current))-score)/eps for v in table.transpose(2,0,1)],axis=1)
        lp = linprog(np.r_[-.25*slope.mean(0),-1],A_ub=np.c_[-slope,np.ones(len(score))],b_ub=score,
                     A_eq=np.c_[[np.ones(len(levels)),levels],[0,0]],b_eq=[1,1],bounds=[(0,None)]*len(levels)+[(None,None)])
        if not lp.success:
            raise ValueError(lp.message)
        best = objective(score)
        candidate = None
        for fraction in 2.**(-np.arange(10)):
            q = weights+fraction*(lp.x[:-1]-weights)
            val = objective(gains(table@q))
            if val>best+1e-5:
                candidate,best = q,val
        if candidate is None:
            break
        weights = candidate
    p = risk.install(base,weights,levels)
    return p,incumbent-choose.scores([p],loads,targets,etas).ravel()


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("services",nargs="+")
    args = parser.parse_args()
    for service in args.services:
        base = design(service,"rule")
        plan,info = choose.choose(base)
        p,gain = improve(base,plan)
        print(service,choose.describe(plan),p.mix or p.spread,flush=True)
        print("Worst and mean model savings in dB before and after")
        for v in (info["gain"],gain):
            print(*np.round([v.min(),v.mean()],4),flush=True)
