"""Pair verified decisions only. Preserve the 057 error definitions and whole-bank intervals."""
from collections import defaultdict
from unittest.mock import patch

import grid58 as g
import cluster57 as c
import report57 as report


def controls(panels):
    old = [*g.arrays(),*g.anchor(),*g.scalar(),*(p for p in g.gaussian() if p.kind!="real")]
    keep = {"joint","author","pair","strict","fixed","new","finite","limited","split","original","even","limited_old"}
    matched = {p.archive:p for p in panels if p.archive}
    direct = [p for p in old if p.name in matched]
    inherited = report.archive([p for p in direct if p.archive])
    frames = defaultdict(list)
    for p in direct:
        q = matched[p.name]
        if (p.key,p.k,p.frames)!=(q.key,q.k,q.frames):
            raise ValueError("Incompatible service")
        for i in range(q.frames):
            if p.seeds(i)!=q.seeds(i):
                raise ValueError("Unpaired frame")
            rows = c.read(c.g.OUT/g.PRIOR,p,i,g.PRIOR)+inherited.get((p.name,i),[])
            frames[q.name,i].extend(r for r in rows if r["arm"] in keep)
    for name,p in matched.items():
        need = {"pair"} if name.startswith("s") else {"joint"} if name.startswith("g") else (
            {"strict","new"} if name.startswith("m8") else {"finite","fixed"} if p.k<320 else {"finite"})
        for i in range(p.frames):
            rows = frames[p.name,i]
            if not need<={r["arm"] for r in rows} or len({(r["arm"],r["db"]) for r in rows})!=len(rows):
                raise ValueError((name,i,"Incomplete or duplicated reference set"))
    print(sum(map(len,frames.values())),"paired control decisions retained")
    return frames


def compare(p,arms):
    order = ("author","capped","joint","abs13","log12","half053","equal053","log13","coupled","resumed") if p.name.startswith("g") else (
        "fixed","refit","limited","limited_old","cap200","original","pair","early","new","finite","split","even","guard",
        "strict","narrow","flat","flat19","adapt_split","adapt_wide","adapt_flat")
    if set(arms)-set(order):
        raise ValueError(f"Unrecognized comparison {set(arms)-set(order)}")
    return [(a,b) for j,b in enumerate(order) if b in arms for a in order[:j] if a in arms]


def metrics(p,i,r,base=report.metrics):
    fields = ("widened","extra_paths","tests","wides","attempts","removed","swaps","adds","skips","restarted","replaced")
    return base(p,i,r) | {k:float(r[k]) for k in fields if k in r}


def merge(dest,code,audit=False):
    panels = defaultdict(list)
    for p in g.panels():
        panels[p.name].append(p)
    archived = controls([group[0] for group in panels.values()])
    results = [[],[],[]]
    for name,group in panels.items():
        p = group[0]
        if audit and not p.archive:
            continue
        frames = []
        for i in range(p.frames):
            rows = list(archived[name,i])
            if not audit:
                for q in group:
                    rows.extend(c.read(dest,q,i,code))
            frames.append(rows)
        with patch.object(report,"compare",compare),patch.object(report,"metrics",metrics):
            for table,data in zip(results,report.estimate(p,frames,draws=32 if audit else 2000),strict=True):
                table.extend(data)
    if audit:
        print("Verified prior grid and estimator on",len(results[0]),"energy points")
        return
    out = dest/"analysis"
    out.mkdir(exist_ok=True)
    for name,rows in zip(("nodes","thresholds","paired"),results,strict=True):
        report.write(out/f"{name}.csv",rows)
        print(len(rows),name)
