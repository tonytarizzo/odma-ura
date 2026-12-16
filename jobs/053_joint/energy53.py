"""Retrospective threshold on the 48 paired K250 seeds. No timing claims on cached decisions."""
from argparse import ArgumentParser
from collections import Counter
import json

import numpy as np

from panels53 import Frame, OUT, joint53, possible, radio, scl, stable, sweep, verify
from curve_stats import audit, compare, crossing, means, resample
from pbs import prior


def cases():
    original = sweep.saved("paired","baseline")
    with (sweep.DATA/"paired-retry.jsonl").open() as f:
        extra = list(map(json.loads,f))
    by_key = {(r["seed"],r["db"]):r for r in extra}
    if len(by_key)!=len(extra):
        raise ValueError("Repeated second path")
    for r in original:
        if 3*r["initial"]>4*r["final"]["length"]:
            a = by_key.pop((r["seed"],r["db"]))
            if any(r[k]!=a[k] for k in ("bank_seed","k","initial")) or a["arm"]!=sweep.DIVERSE:
                raise ValueError("Mismatched calibration")
            verify(a)
        else:
            a = dict(r,arm=sweep.DIVERSE)
        yield r,a
    if by_key:
        raise ValueError("Unexpected second path")


def results(d,mode):
    return OUT/f"{'energy' if mode=='belief' else mode}-{d}.jsonl"


def measure(nodes,mode):
    scl.install()
    source = list(cases())
    for d in sorted(nodes,reverse=True):
        trials = [(r,a) for r,a in source if r["db"]==d]
        if len(trials)!=48:
            raise ValueError("Incorrect energy grid")
        cached = {}
        if mode in ("target","target-release"):
            with results(d,"belief" if mode=="target" else "release").open() as stream:
                cached = {r["seed"]:r for r in map(json.loads,stream) if r["attempt"]}
        with results(d,mode).open("x") as f:
            for r,a in trials:
                out = Counter(dict(a["action"]))
                row = dict(a,arm="053",attempt=False,method=mode)
                if r["seed"] in cached:
                    row = dict(cached[r["seed"]],method=mode)
                elif possible(a,out,mode):
                    model = stable.geometry(r["bank_seed"],"shelf")
                    obs,labels = radio.transmit(model,0,r["seed"],r["k"],d/100)
                    frame = Frame(model,obs.y)
                    if joint53.shortage(frame,out,mode):
                        earlier = Counter(dict(r["action"]))
                        pool = earlier.copy()
                        if not mode.endswith("release") and "shift" in a:
                            info = stable.project(frame)[3]
                            rebuilt,meta = stable.diversify(frame,earlier,dict(info,calls=r["calls"]))
                            if rebuilt!=out or "alternative" not in meta:
                                raise ValueError("Second path did not reproduce")
                            pool |= Counter(dict(meta["alternative"]))
                        elif not mode.endswith("release") and earlier!=out:
                            raise ValueError("Change without an alternative")
                        final,stats = joint53.extend(frame,out,pool,mode=mode)
                        row.update(action=sorted(final.items()),final=radio.score(labels,final),attempt=True,
                                   steps=stats["steps"],selected=stats["selected"])
                        print(d,r["seed"],a["final"]["miss"],row["final"]["miss"],flush=True)
                    del frame,obs,model
                verify(row)
                print(json.dumps(row,allow_nan=False),file=f,flush=True)


def recorded(d,mode):
    if mode=="tiered":
        full = {r["seed"]:r for r in recorded(d,"belief") if r["attempt"]}
        return [full.get(r["seed"],r) for r in recorded(d,"target-release")]
    with results(d,mode).open() as f:
        new = list(map(json.loads,f))
    if len({r["seed"] for r in new})!=48 or len(new)!=48 or any(
            r["db"]!=d or r["arm"]!="053" or r.get("method","belief")!=mode for r in new):
        raise ValueError("Incomplete node")
    return new


def report(nodes,mode):
    source = list(cases())
    baseline = [a for _,a in source]
    seeds = sorted({r["seed"] for r in baseline})
    rows = baseline+list(prior(seeds))
    for d in sorted(nodes):
        new = recorded(d,mode)
        if mode!="belief":
            ref = "target" if mode in ("target-release","tiered") else "belief"
            rows.extend(dict(r,arm="053 "+ref) for r in recorded(d,ref))
        rows += new
        print(d,"attempts",sum(r["attempt"] for r in new),"052 / 053 mean miss and false %",end=" ")
        for group in ([r for r in baseline if r["db"]==d],new):
            print(np.round(100*np.mean([verify(r)[:2] for r in group],0),4),end=" ")
        print()
    arms = {name:sorted({r["db"] for r in rows if r["arm"]==name}) for name in {r["arm"] for r in rows}}
    table = audit(rows,arms,dict.fromkeys(seeds,250))
    curves = resample(seeds,table,arms)
    for name in [sweep.DIVERSE,"053"]:
        x = means(seeds,table,name,arms[name])[:,:,:2]
        loo = crossing(arms[name],(x.sum(0)-x)/(len(seeds)-1))[:,1]
        print(name,"leave one frame out, min/max dB",np.round([loo.min(),loo.max()],5))
    for name,c in sorted(curves.items()):
        print(name,np.round(c[0],5))
        if name!="053":
            loss = compare(c,curves["053"])
            print("saving, grid interval, censored resamples",np.round([loss["point"],*loss["grid"]],5),loss["censored"])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("nodes",type=int,nargs="+")
    parser.add_argument("--mode",choices=["belief","release","target","target-release","tiered"],default="belief")
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    if args.mode=="tiered" and not args.report:
        parser.error("Use --report after belief, target and target-release")
    (report if args.report else measure)(args.nodes,args.mode)
