"""Re-score saved lists. Compare the last entry into compliance on a common set of public installations."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json

import numpy as np

from study57 import OUT, SERVICES, read, tasks, prev, s
from report55 import crossing

ARRAYS = ("four100","four200","four250","four320","long100","long200","long320","six320","short320")
SCALAR = ("scalar100","scalar200","scalar300","repeatcheck")
CHECKS = ("fourcheck","sixcheck","longcheck","extra4","extra6","extra4check")
TARGETS = (.10,.02)


def stages(name,folder="pairs"):
    for task in tasks(name):
        seed,public,service,k,grid = task
        data = json.loads((OUT/folder/name/f"{seed}.json").read_text())
        if sorted((r["seed"],r["db"]) for r in data)!=sorted((seed,db) for db in grid["review"]):
            raise ValueError("Missing or duplicate replay")
        for r in data:
            yield (seed,r["db"]),r


def restored(name,rows,mode="pairs"):
    replay = dict(stages(name,mode))
    for r in rows:
        seed,k = r["seed"],r["k"]
        p = replay.pop((seed,r["db"]))
        words = s.words(seed,k,SERVICES[r["service"]][0])
        first = r["action"][:len(r["action"])-len(r["extra"])]
        last = r["action"]+p["added"]
        if first+r["extra"]!=r["action"] or not len(set(last))==len(last)<=s.CAP:
            raise ValueError("Invalid append")
        if not r["spent"]<=p["total"]<=r["plan"]["allowance"] or not 0<=p["paired"]<=len(p["added"]) or p["paired"]%2:
            raise ValueError("Invalid spend or pair count")
        if any(p[key]!=v for key,v in prev.score(words,last).items()):
            raise ValueError("Invalid replay score")
        prefix = lambda w:w>> (r["plan"]["service"]["bits"]-r["plan"]["j"])
        used = {prefix(w) for w in first}
        if any(prefix(w) not in used for w in r["extra"]):
            raise ValueError("Not a claimed placement")
        for a,b in zip(p["added"][:p["paired"]:2],p["added"][1:p["paired"]:2]):
            if prefix(a) in used or prefix(a)!=prefix(b):
                raise ValueError("Not a new pair")
            used.add(prefix(a))
        for arm,action,seconds in [("rule",first,r["seconds"]-r["review_seconds"]),("review",r["action"],r["seconds"]),
                                   ("pairs",last,r["seconds"]+p["seconds"])]:
            if mode!="pairs":
                if arm!="pairs":
                    continue
                if mode=="control" and p["paired"]:
                    raise ValueError("Unexpected pair in ordinary cleanup")
                arm = mode
            yield dict(r,arm=arm,action=action,seconds=seconds,**prev.score(words,action))
    if replay:
        raise ValueError("Unexpected replay")


def decisions(name):
    rows = read(name)
    if name=="four320" and (OUT/"nostress").exists():
        rows.extend(read("nostress"))
    if name=="fourcheck" and (OUT/"evencheck").exists():
        rows.extend(read("evencheck"))
        rows.extend(read("stressedge"))
    if name=="longcheck":
        rows.extend(read("longedge"))
    if rows[0]["arm"]!="review":
        return rows
    primary = rows
    rows = list(restored(name,primary))
    if name in ("scalar300","repeatcheck"):
        edge = "edge300" if name=="scalar300" else "edgecheck"
        if (OUT/edge).exists():
            rows.extend(read(edge))
        for mode in ("control","resume"):
            if (OUT/mode/name).exists():
                rows.extend(restored(name,primary,mode))
    if name in ("scalar100","scalar200"):
        edge = name.replace("scalar","edge")
        rows.extend(restored(edge,read(edge)))
    comparison = OUT/("yan300" if name=="scalar300" else "yancheck")
    if name in ("scalar300","repeatcheck") and comparison.exists():
        for seed,public,service,k,grid in tasks(name):
            data = json.loads((comparison/f"{seed}.json").read_text())
            if sorted(r["db"] for r in data)!=sorted(grid["review"]):
                raise ValueError("Incomplete Yan grid")
            for r in data:
                if (r["seed"],r["public"],r["service"],r["k"],r["arm"])!=(seed,public,service,k,"yan"):
                    raise ValueError("Unmatched Yan decision")
                action = r["action"]
                if not len(set(action))==len(action)<=k or any(r[a]!=v for a,v in prev.score(s.words(seed,k,100),action).items()):
                    raise ValueError("Invalid Yan measurement")
            rows.extend(data)
    return rows


def grid(rows,arm):
    group = [r for r in rows if r["arm"]==arm]
    db = np.unique([r["db"] for r in group])
    banks = np.unique([r["public"] for r in group])
    pairs = {(r["public"],r["seed"]) for r in rows}
    if len(group)!=len(pairs)*len(db) or {(r["public"],r["seed"],r["db"]) for r in group}!={(*p,d) for p in pairs for d in db}:
        raise ValueError("Unpaired or duplicate frame")
    cells = defaultdict(list)
    for r in group:
        cells[r["public"],r["db"]].append(r["combined"])
    rates = np.array([[np.mean(cells[b,x]) for x in db] for b in banks])
    if not np.isfinite(rates).all() or not len(banks):
        raise ValueError("Missing rates")
    return db,rates


def thresholds(db,rates,target):
    # Vectorized form of 055's last crossing for bootstrap draws. No extrapolation.
    bad = rates>target
    j = len(db)-1-bad[:,::-1].argmax(1)
    ok = bad.any(1)&(j<len(db)-1)
    result = np.full(len(rates),np.nan)
    left = j[ok]
    a,b = rates[ok,left],rates[ok,left+1]
    result[ok] = db[left]+(a-target)/(a-b)*(db[left+1]-db[left])
    return result


def summaries(name,rows,draws=3000,reference_arm=None):
    size = len({r["public"] for r in rows})
    weights = np.random.default_rng(57001).multinomial(size,np.full(size,1./size),size=draws)/size
    arms = sorted({r["arm"] for r in rows})
    for target in TARGETS:
        estimates = {}
        for arm in arms:
            db,rates = grid(rows,arm)
            estimates[arm] = crossing(db,rates.mean(0),target),thresholds(db,weights@rates,target)
        for arm,((status,x,lo,hi),sample) in estimates.items():
            base = reference_arm or ("new_rule" if arm.startswith("new_") else "rule")
            if base not in estimates:
                base = arms[0]
            (_,y,_,_),reference = estimates[base]
            valid = np.isfinite(sample+reference)
            gain = y-x if x is not None and y is not None else None
            l,h = (np.quantile((reference-sample)[valid],[.025,.975]) if valid.any() else (None,None))
            yield dict(panel=name,target=target,arm=arm,status=status,db=x,left=lo,right=hi,base=base,saved=gain,
                       valid=valid.mean(),low=l,high=h,banks=size)


def metrics(name,rows):
    by = defaultdict(list)
    for r in rows:
        by[r["arm"],r["db"]].append(r)
    for (arm,d),group in sorted(by.items()):
        k = group[0]["k"]
        yield dict(panel=name,arm=arm,db=d,frames=len(group),k=k,combined=np.mean([r["combined"] for r in group]),
                   miss=sum(r["miss"] for r in group),false=sum(r["false"] for r in group),
                   false_rate=np.mean([r["false"]/max(1,len(r["action"])) for r in group]),
                   severe=sum(2*r["miss"]>=k for r in group),opening=np.mean([r["first"] for r in group]),
                   seconds=np.mean([r["seconds"] for r in group]))


def save(name,items):
    with (OUT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def report(names):
    summary,nodes = [],[]
    print("panel target arm Eb/N0 baseline saved(dB) bootstrap-bracketed% conditional-95%-range")
    fmt = lambda x:"–" if x is None else f"{x:.3f}"
    for name in names:
        rows = decisions(name)
        nodes.extend(metrics(name,rows))
        for r in summaries(name,rows):
            if name in ("repeatcheck","sixcheck") and r["target"]==.10:
                continue
            if name=="extra4check" and r["target"]==.02:
                continue
            summary.append(r)
            print(name,r["target"],r["arm"],fmt(r["db"]) if r["db"] is not None else r["status"],r["base"],
                  fmt(r["saved"]),round(100*r["valid"]),fmt(r["low"]),fmt(r["high"]))
    return summary,nodes


def contrasts():
    for name,bases in [("scalar300",("yan","review","control","pairs")),("repeatcheck",("yan","review","control","pairs")),
                       ("four100",("fixed",)),("four200",("fixed",)),("four320",("rule","wide","new_wide")),
                       ("fourcheck",("wide","even")),("long320",("rule","even"))]:
        rows = decisions(name)
        if any(base not in {r["arm"] for r in rows} for base in bases):
            raise ValueError("Incomplete comparison")
        for base in bases:
            for r in summaries(name,rows,reference_arm=base):
                if r["arm"]!=base and not (name=="repeatcheck" and r["target"]==.10):
                    yield r


def boundary():
    for name in ("boundary0","boundary1","boundary64","boundary75","onecheck"):
        rows = read(name)
        k = rows[0]["k"]
        for db in (9.5,18.):
            group = [r for r in rows if r["db"]==db]
            eligible = recovered = false = 0
            for r in group:
                extra = r["extra"]+r["cleanup"]
                initial = r["action"][:len(r["action"])-len(extra)]
                if initial+extra!=r["action"] or (len(initial)<64 and extra):
                    raise ValueError("Invalid recovery trigger or output order")
                eligible += 64<=len(initial)<320
                truth = set(s.words(r["seed"],k,100))
                recovered += len(truth.intersection(extra))
                false += len(set(extra)-truth)
            yield dict(panel=name,k=k,db=db,frames=len(group),eligible=eligible,added_true=recovered,added_false=false,
                       false=sum(r["false"] for r in group),miss=sum(r["miss"] for r in group),
                       combined=np.mean([r["combined"] for r in group]))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("names",nargs="*")
    args = parser.parse_args()
    summary,nodes = report(args.names or ARRAYS+SCALAR+CHECKS)
    if not args.names:
        paired = list(contrasts())
        low = list(boundary())
        for panel,arms in [("four320",("even","new_even")),("scalar300",("resume","yan")),("repeatcheck",("resume","yan"))]:
            if not set(arms).issubset(r["arm"] for r in summary if r["panel"]==panel):
                raise ValueError(f"Incomplete comparison in {panel}")
        for panel in ("scalar300","repeatcheck"):
            if not any(r["panel"]==panel and r["arm"]=="rule" and r["db"]==23. for r in nodes):
                raise ValueError(f"Missing edge check in {panel}")
        save("crossings.csv",summary)
        save("measurements.csv",nodes)
        save("paired.csv",paired)
        save("boundary.csv",low)
