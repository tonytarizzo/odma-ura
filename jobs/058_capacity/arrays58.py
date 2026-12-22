"""Fixed public geometries and blind receiver controls on independent Rayleigh channels."""
from dataclasses import replace
from time import perf_counter

import receiver57 as rx
import sys
from pathlib import Path
sys.path.insert(0,str(Path(rx.__file__).parent/"readback"))
from scalar import shorten
import soft

s, t = rx.s, rx.t
ADAPTIVE = {"adapt_split":"split","adapt_flat":"flat","adapt_wide":"new"}


def plan(key, arm):
    arm = ADAPTIVE.get(arm,arm)
    if arm in ("fixed","refit"):
        return t.prior.design(key,"fixed")
    if arm=="cap200":
        return replace(rx.plan(key,"new"),spread=.625)
    if arm=="flat19":
        return replace(rx.plan(key,"strict"),spread=0.)
    if arm=="guard":
        fraction,low = {(100,3200,4):(9/16,.50),(128,3200,8):(11/16,.75)}[key]
        high = (1-fraction*low)/(1-fraction)
        return rx.install(t.prior.design(key,"rule"),(fraction,1-fraction),(low,high))
    return rx.plan(key,arm)


def run(scenario, *, arm):
    if arm in ADAPTIVE:
        import adaptive58
        return adaptive58.run(scenario)
    if arm=="early":
        return shorten(scenario)
    if arm=="fixed":
        return t.prior.run(scenario,arm="fixed")
    receiver = {"refit":"new","cap200":"new","guard":"new","flat19":"strict","original":"pair"}.get(arm,arm)
    return rx.run(scenario,arm=receiver)


def evaluate(panel,i):
    seed,public = panel.seeds(i)
    bank = None
    for arm,grid in panel.grid.items():
        p = plan(panel.key,arm)
        geometry = p.length,p.quiet,p.j
        if bank is None or geometry!=previous:
            bank = s.geometry(p,public)
            previous = geometry
        book = replace(bank,energy=s.energy(p),r=p.r)
        for db in grid:
            frame,_,v = s.transmit(p,book,seed,panel.k,db)
            start = perf_counter()
            out,meta = run(frame,arm=arm)
            seconds = perf_counter()-start
            if meta["spent"]>p.allowance+1.e-8 or len(out)>320 or len(out)!=out.total():
                raise ValueError("Over budget or duplicate return")
            extra = {}
            if arm in ADAPTIVE:
                wide = sum(k for _,k in meta["widened"])
                extra = dict(trigger=bool(wide),widened=wide,extra_paths=meta["extra_paths"])
            yield dict(arm=arm,db=db,action=list(out),seconds=seconds,noise=meta["vhat"]/v,raw=meta["raw"],
                       spent=meta["spent"],exhausted=meta["exhausted"],opening=meta["rounds"][0][1],
                       passes=len(meta["rounds"]),calls=meta["calls"]+extra.get("widened",0),
                       veto=meta["veto"],**extra)
        del book, frame
