"""Merge complete paired actions only. Retain missing crossings and stage-specific failure rates."""
from collections import Counter, defaultdict
import csv
import json

import numpy as np

from common import score,s
import readout
import study55 as st

TARGETS = (.10,.02)


def archived_row(p,i,arm,r,action,**meta):
    from cluster55 import validate
    seed,public = p.seeds(i)
    if (r["seed"],r["bank"])!=(seed,public):
        raise ValueError("Unexpected prior frame or bank")
    result = score(s.words(seed,p.k,100),action)
    row = dict(arm=arm,action=action,db=r["db"],seconds=r["seconds"],**result,**meta)
    return validate(row,p,i)


def controls(p,i):
    if p.old in ("anchor","large"):
        seed,public = p.seeds(i)
        _,_,_,grid = next(a for a in st.final54.panels() if a[:3]==(p.old,p.k,p.frames))
        task = (seed,public,p.old,p.k,grid)
        for r in st.final54.read(readout.PREV/"cluster"/readout.ARRAY,task,readout.ARRAY):
            if r["arm"] not in ("final","paper"):
                continue
            arm = "rule" if r["arm"]=="final" else "pilot"
            more = dict(exhausted=int(r["exhausted"]),veto=int(r["veto"])) if arm=="rule" else dict(
                detected=len(set(r["detected"]) & {w>>85 for w in s.words(seed,p.k,100)}))
            yield archived_row(p,i,arm,r,r["action"],first=r["first_ok"],passes=len(r["rounds"]),**more)
    name = "li8" if p.name=="load100" else p.old
    if name not in ("li8","li16","yan","real"):
        return
    levels = readout.PANELS[name][-1]
    for r in readout.panel(name,[i],levels)[0]:
        if name.startswith("li"):
            yield archived_row(p,i,"li",r,r["ca"],detected=r["pilot"],kept=r["retained"],selected=r["joint"],
                               candidates=r["length"])
        else:
            words = set(s.words(r["seed"],p.k,100))
            history = r["history"]
            first = r["verified"][:history[0][1]] if history else []
            yield archived_row(p,i,"yan",r,r["verified"],first=len(words.intersection(first)),passes=len(history))
    if name=="li8":
        return
    seed,public = p.seeds(i)
    if name=="li16":
        levels = [-9.5,-9.,-8.5,-8.,-7.,-6.,-4.]
        raw = [json.loads((readout.PREV/"li_check/runs"/f"sixteen_{x}_{i}.json").read_text()) for x in levels]
    elif name=="yan":
        levels = [8.8,9.2,9.6,10.,10.4]
        folder = readout.PREV/"comparator_checks"
        raw = [r for tag in ("ours","low") for r in json.loads((folder/f"{tag}-{i}.json").read_text())]
    else:
        levels = [2.8,3.,3.4]
        path, = (st.ROOT/"results/dec51_stalls/cluster/records").glob(f"shelf.diverse.blind*/{seed}.jsonl")
        raw = [dict(seed=r["seed"],bank=r["bank_seed"],db=r["db"]/100,action=list(dict(r["action"])),seconds=r["seconds"])
               for r in map(json.loads,path.read_text().splitlines())]
    for db,expected in zip(levels,readout.paired(name,[i],levels)[0]):
        r, = [a for a in raw if a["db"]==db]
        if name!="real" and r["plan"]!=st.bench54.identity(st.design(p.key,"rule")):
            raise ValueError("Prior receiver mismatch")
        extra = {} if name=="real" else dict(first=r["first_ok"],exhausted=int(r["exhausted"]),veto=int(r["veto"]))
        row = archived_row(p,i,"gmac" if name=="real" else "rule",r,r["action"],**extra)
        if any(row[k]!=v for k,v in expected.items()):
            raise ValueError("Prior score mismatch")
        yield row


def archive(panels):
    if st.final54.release()!=readout.ARRAY:
        raise ValueError("054 sources no longer match the prior measurements")
    old = {}
    for p in panels:
        template = None
        for i in range(p.frames):
            rows = list(controls(p,i))
            keys = {(r["arm"],r["db"]) for r in rows}
            if (template is not None and template!=keys) or len(keys)!=len(rows) or any(db in p.grid.get(a,[]) for a,db in keys):
                raise ValueError(f"Prior grid incomplete or repeated for {p.name}")
            template = keys
            old[p.name,i] = rows
    print("Verified",sum(map(len,old.values())),"archived decisions for reuse")
    return old


def crossing(grid,rates,target):
    # Last transition into compliance. Keep nonmonotone endpoints visible.
    ok = rates<=target
    if not ok[-1]:
        return ("reversal" if ok.any() else "unreached"),None,grid[-1],None
    if ok.all():
        return "below grid",None,None,grid[0]
    j = np.flatnonzero(~ok)[-1]
    alpha = (rates[j]-target)/(rates[j]-rates[j+1])
    return "bracketed",grid[j]+alpha*(grid[j+1]-grid[j]),grid[j],grid[j+1]


def summarize(p,frames,comparisons=None):
    if len(frames)!=p.frames:
        raise ValueError("Incomplete frame count")
    by = defaultdict(list)
    for rows in frames:
        if len(set((r["arm"],r["db"]) for r in rows))!=len(rows):
            raise ValueError("Duplicate decision")
        for r in rows:
            by[r["arm"],r["db"]].append(r)
    base = dict(panel=p.name,bits=p.key[0],uses=p.key[1],m=p.key[2],law="real unit" if p.real else "Rayleigh",
                k=p.k,frames=p.frames)
    nodes,thresholds = [],[]
    for (arm,db),rows in sorted(by.items()):
        if len(rows)!=p.frames:
            raise ValueError("Incomplete grid")
        def avg(key):
            return np.mean([r[key] for r in rows]) if all(key in r for r in rows) else None
        node = dict(**base,arm=arm,db=db,miss=avg("miss")/p.k,false=np.mean([r["false"]/max(1,r["length"]) for r in rows]),
                    combined=avg("combined"),seconds=avg("seconds"),severe=np.mean([2*r["miss"]>=p.k for r in rows]),
                    empty=np.mean([r["length"]==0 for r in rows]))
        if not np.isclose(node["combined"],node["miss"]+node["false"]):
            raise ValueError("Inconsistent combined error")
        for key in ("detected","kept","selected","first","candidates","eligible","passes","exhausted","veto"):
            node[key] = avg(key)
        node["no_start"] = np.mean([r["first"]==0 for r in rows]) if node["first"] is not None else None
        nodes.append(node)
    # The same frame resamples apply to every method and energy in this panel.
    resamples = np.random.default_rng(5519).integers(p.frames,size=(500,p.frames))
    draws = {}
    for arm in sorted({a for a,_ in by}):
        grid = np.array(sorted(db for a,db in by if a==arm))
        values = np.array([[r["combined"] for r in by[arm,db]] for db in grid])
        rates = values.mean(1)
        for target in TARGETS:
            status,db,lo,hi = crossing(grid,rates,target)
            boots = [crossing(grid,a,target)[1] for a in values[:,resamples].mean(2).T]
            draws[arm,target] = np.array(boots,float)
            finite = [x for x in boots if x is not None]
            interval = np.quantile(finite,[.025,.975]) if len(finite)==len(boots) and db is not None else (None,None)
            thresholds.append(dict(**base,arm=arm,target=target,status=status,db=db,left=lo,right=hi,
                                   best_error=min(rates),best_tested_db=grid[np.argmin(rates)],
                                   fraction_bracketed=len(finite)/len(boots),low=interval[0],high=interval[1]))
    if comparisons is not None:
        for r in thresholds:
            for ref in ("rule","fixed"):
                if ref==r["arm"] or (ref,r["target"]) not in draws or (ref=="fixed" and r["arm"]=="rule"):
                    continue
                target,arm = r["target"],r["arm"]
                other = next(z for z in thresholds if z["arm"]==ref and z["target"]==target)
                boot = draws[arm,target]-draws[ref,target]
                saving = lo = hi = None
                if r["db"] is not None and other["db"] is not None:
                    saving = r["db"]-other["db"]
                    if np.isfinite(boot).all():
                        lo,hi = np.quantile(boot,[.025,.975])
                comparisons.append(dict(**base,arm=arm,reference=ref,target=target,saving=saving,
                                        fraction_bracketed=np.isfinite(boot).mean(),low=lo,high=hi))
    return nodes,thresholds


def save(path,rows):
    with path.open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def loss_groups(directory,panels,results):
    # Group by our transmitted class or prefix, even for Yan, to compare the same messages.
    groups = defaultdict(Counter)
    for p in panels:
        if p.name not in ("m4k200","b128","single300"):
            continue
        scalar = p.name=="single300"
        db = {"m4k200":-1,"b128":-4,"single300":18}[p.name]
        plan = st.design(p.key,"rule")
        energy = s.energy(plan)
        for i in range(p.frames):
            words = s.words(p.seeds(i)[0],p.k,p.key[0])
            counts = Counter(w>>plan.payload for w in words)
            for arm in (("rule","yan") if scalar else ("rule","fixed")):
                row, = [r for r in results[p.name,i] if r["arm"]==arm and r["db"]==db]
                seen = set(row["action"])
                for word in words:
                    prefix = word>>plan.payload
                    if scalar:
                        group = "repeated" if counts[prefix]>1 else "unique"
                    else:
                        group = "weakest" if energy[prefix]==energy[0] else "higher"
                    count = groups[p.name,db,arm,group]
                    count["sent"] += 1
                    count["missed"] += word not in seen
    save(directory/"loss_groups.csv",[dict(panel=p,db=db,arm=a,group=g,**count) for (p,db,a,g),count in groups.items()])


def preview(directory,panels,old,local):
    from graphs55 import preview,unit
    nodes,thresholds = [],[]
    for p in panels:
        if p.local or p.name=="load100":
            frames = [old[p.name,i]+local.get((p.name,i),[]) for i in range(p.frames)]
            ns,ts = summarize(p,frames)
            nodes.extend(ns)
            thresholds.extend(ts)
    save(directory/"nodes.csv",nodes)
    save(directory/"thresholds.csv",thresholds)
    preview(directory,nodes)
    unit(directory,nodes)
    for r in thresholds:
        if r["panel"].startswith("load"):
            print(r["panel"],r["arm"],r["target"],round(r["db"],3) if r["db"] is not None else r["status"])


def merge(directory,panels,results):
    from graphs55 import figures
    old = archive(panels)
    nodes,thresholds,comparisons = [],[],[]
    for p in panels:
        frames = [old[p.name,i]+results[p.name,i] for i in range(p.frames)]
        ns,ts = summarize(p,frames,comparisons)
        nodes.extend(ns)
        thresholds.extend(ts)
    save(directory/"nodes.csv",nodes)
    save(directory/"thresholds.csv",thresholds)
    save(directory/"paired.csv",comparisons)
    loss_groups(directory,panels,results)
    figures(directory,nodes,thresholds)
    print(directory,len(nodes),"energy points")
    for r in thresholds:
        if r["panel"].startswith("load"):
            print(r["panel"],r["arm"],r["target"],round(r["db"],3) if r["db"] is not None else r["status"])
