"""Paired cold-start experiments. All experiment identifiers stay outside the receiver."""
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB.parent/"052_blind_noise"))
import sweep
from sweep import Frame, radio, scl, stable, verify
from curve_stats import truth
import joint53

OUT = JOB.parents[1]/"results/dec53_joint"


def design(panel):
    if panel=="check":
        for seed in range(5380001,5380049):
            yield seed,250,210,seed
    elif panel in ("fixed", "random"):
        for i in range(32):
            for j,(k,d) in enumerate([(250,225),(275,250),(320,350)]):
                seed = 5360001 + 3*i + j
                yield seed, k, d, seed if panel=="random" else 5360991+i%4
    elif panel in ("low","high"):
        off = 0 if panel=="low" else 2
        levels = [(250,215),(275,245),(300,280),(320,335)]
        for i in range(16):
            for j in range(off,off+2):
                seed = 5370001+4*i+j
                yield seed,*levels[j],seed
    else:
        raise ValueError(panel)


def baseline(panel):
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = {s:(k,{sweep.DIVERSE:[d]},bank) for s,k,d,bank in design(panel)}
    sweep.measure(OUT/f"{panel}.jsonl",jobs,2 if panel=="check" else 1)


def rows(panel):
    if panel=="dev":
        return sweep.saved("follow","extra",[sweep.DIVERSE])
    if panel=="margin":
        group = sweep.saved("margin","step",["shelf.robust.blind"])
        if any(r["entry"]!=r["action"] for r in group):
            raise ValueError("Collision check changed the previous output")
        return [dict(r,entry=r["primary"],seconds=r["seconds"]-r["extra_seconds"],
                     extra_seconds=r["diversity_seconds"],arm=sweep.DIVERSE) for r in group]
    if panel=="returned":
        import pbs
        code = pbs.release()
        return [r for seed,job in pbs.schedule().items() for r in pbs.records(pbs.CLUSTER,code,seed,job)
                if r["arm"]==pbs.SECOND]
    jobs = {s:(k,{sweep.DIVERSE:[d]},bank) for s,k,d,bank in design(panel)}
    return sweep.read(OUT/f"{panel}.jsonl",jobs)


def replay(panel,mode,primary):
    scl.install()
    path = OUT/f"{panel}-{mode}{'-first' if primary else ''}.jsonl"
    source = joint53.EARLY.get(mode)
    records = audited(panel,source) if source else rows(panel)
    with path.open("x") as stream:
        for r in records:
            action = Counter(dict(r["entry" if primary else "action"]))
            if "extension" in r:
                print(json.dumps(r["extension"],allow_nan=False),file=stream,flush=True)
                continue
            if not possible(r,action,mode):
                continue
            m = stable.geometry(r["bank_seed"],"shelf")
            obs,labels = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
            frame = Frame(m,obs.y)
            start = perf_counter()
            if not joint53.shortage(frame,action,mode):
                continue
            pool = action if primary else Counter(dict(r["entry"])) | Counter(dict(r.get("alternative",[])))
            out,info = joint53.extend(frame,action,pool,mode=mode)
            elapsed = perf_counter()-start
            saved = dict(seed=r["seed"],k=r["k"],db=r["db"],bank_seed=r["bank_seed"],elapsed=elapsed,
                         action=sorted(out.items()),final=radio.score(labels,out),**info)
            print(json.dumps(saved,allow_nan=False),file=stream,flush=True)
            print(r["seed"],mode,"seconds",round(elapsed,1),info["steps"],info["rounds"],
                  [(score["miss"],score["false"]) for score in (radio.score(labels,action),radio.score(labels,dict(info["partial"])),
                                                                radio.score(labels,dict(info["offered"])),saved["final"])],flush=True)
            del frame,obs,m


def possible(r,action,mode):
    upper = max(0,min(r["initial"],radio.MAX_K))
    return joint53.short(upper,action.total(),mode)


def audited(panel,mode,primary=False):
    if mode=="tiered":
        full = {(r["seed"],r["db"]):r["extension"] for r in audited(panel,"belief") if "extension" in r}
        small = audited(panel,"target-release")
        for r in small:
            large = full.pop((r["seed"],r["db"]),None)
            if large is not None:
                if "extension" not in r:
                    raise ValueError("Triggers are not nested")
                r["extension"] = large
        if full:
            raise ValueError("Extra large-shortage response")
        return small
    base = rows(panel)
    path = OUT/f"{panel}-{mode}{'-first' if primary else ''}.jsonl"
    with path.open() as stream:
        extra = list(map(json.loads,stream))
    extra = [r for r in extra if not r.get("skip")]
    cases = {(r["seed"],r["db"]):r for r in extra}
    if len(extra)!=len(cases):
        raise ValueError("Repeated replay row")
    for r in base:
        seed,k = r["seed"],r["k"]
        old = r["entry" if primary else "action"]
        if not possible(r,Counter(dict(old)),mode):
            continue
        new = cases.pop((seed,r["db"]),None)
        if new is None:
            m = stable.geometry(r["bank_seed"],"shelf")
            obs,_ = radio.transmit(m,0,seed,k,r["db"]/100)
            if joint53.shortage(Frame(m,obs.y),Counter(dict(old)),mode):
                raise ValueError(f"Missing eligible replay at {seed}")
            del m,obs
            continue
        if any(new[key]!=r[key] for key in ("bank_seed","k","db")) or new["elapsed"]<=0:
            raise ValueError("Inconsistent condition or timing")
        action = dict(new["action"])
        if len(action)!=len(new["action"]) or radio.score(truth(seed,k)[0],action)!=new["final"]:
            raise ValueError("Bad replay score")
        if new["action"]!=(new["offered"] if new["selected"] else old):
            raise ValueError("Invalid selection")
        if new["selected"] and (new["gain"]<=0. or sum(action.values())<=sum(dict(old).values())):
            raise ValueError("Unexpected switch")
        r["extension"] = new
    if cases:
        raise ValueError("Unexpected replay")
    return base


def discoveries(group,primary):
    """Which recovered copies are absent from both earlier returned lists?"""
    result = np.zeros((2,3),int)
    for r in group:
        if "extension" not in r:
            continue
        old = Counter(dict(r["entry" if primary else "action"]))
        pool = old if primary else Counter(dict(r["entry"])) | Counter(dict(r.get("alternative",[])))
        sent = Counter(truth(r["seed"],r["k"])[0])
        for i,stage in enumerate(("partial","action")):
            new = Counter(dict(r["extension"][stage]))
            result[i] += [((new & sent)-(base & sent)).total() for base in (old,pool)] + [((old & sent)-(new & sent)).total()]
    return result


def report(panel,mode,primary):
    panels = {"banks":("random","fixed"),"stress":("low","high")}.get(panel,(panel,))
    data = [r for name in panels for r in audited(name,mode,primary)]
    keys = [("all","all")] if len(panels)>1 else sorted({(r["k"],r["db"]) for r in data})
    for k,d in keys:
        group = data if k=="all" else [r for r in data if r["k"]==k and r["db"]==d]
        print(panel,mode,k,d,len(group),"trigger count",sum("extension" in r for r in group))
        print("True copies gained / outside earlier lists / lost, before and after cancellation",discoveries(group,primary))
        for key in ("entry","action","partial","offered","selected"):
            scores = []
            for r in group:
                e = r.get("extension",{})
                initial = r["entry" if primary else "action"]
                if key in ("entry","action"):
                    output = r[key]
                else:
                    output = e.get("action" if key=="selected" else key,initial)
                score = radio.score(truth(r["seed"],r["k"])[0],dict(output))
                time = verify(r)[11]
                if key=="entry" or (primary and key!="action"):
                    time -= r["extra_seconds"]
                if key=="selected":
                    time += e.get("elapsed",0.)
                scores.append([100*score["miss"]/r["k"],100*score["false"]/max(1,score["length"]),
                               2*score["miss"]>=r["k"],score["miss"],score["false"],time])
            a = np.array(scores)
            print(key,"miss / false %, severe, misses, false copies",np.round(a[:,:2].mean(0),4),a[:,2:5].sum(0).astype(int),
                  "mean p95 max s",np.round([a[:,5].mean(),*np.quantile(a[:,5],[.95,1.])],2)
                  if panel!="returned" and key not in ("offered","partial") else "-")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=["dev","margin","fixed","random","low","high","check","returned","banks","stress"])
    parser.add_argument("--mode",choices=joint53.METHODS)
    parser.add_argument("--primary",action="store_true")
    parser.add_argument("--report",action="store_true")
    args = parser.parse_args()
    if args.panel in ("banks","stress") and not args.report:
        parser.error("Use --report to pool the individual panels")
    if args.mode=="tiered" and (not args.report or args.primary):
        parser.error("Use --report after belief and target-release")
    if args.mode in joint53.EARLY and args.primary:
        parser.error("The target study uses the final 052 decision")
    if not args.mode and (args.report or args.primary or args.panel in ("dev","margin","returned")):
        parser.error("--mode required for replay or reporting")
    if args.report:
        report(args.panel,args.mode,args.primary)
    elif args.mode:
        replay(args.panel,args.mode,args.primary)
    else:
        baseline(args.panel)
