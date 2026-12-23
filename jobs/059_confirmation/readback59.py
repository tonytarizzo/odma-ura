"""Join complete raw lists on their recorded observation seeds, never on averages or panel labels alone."""
from collections import defaultdict
from itertools import combinations
from unittest.mock import patch

import cluster59 as job
import report57 as report
import report58

c,g = job.c,job.previous.g


def aligned(p,q):
    if (p.key,p.k,p.frames)!=(q.key,q.k,q.frames) or any(p.seeds(i)!=q.seeds(i) for i in range(p.frames)):
        raise ValueError(f"Unpaired observations for {p.name}")


def archive(groups):
    anchors = {p.name:p for p in g.anchor() if p.k>=10}
    old = {p.name:p for p in g.panels() if p.kind=="array" and p.name in anchors}
    if old.keys()!=anchors.keys():
        raise ValueError("Incomplete prior load curve")
    groups["m8k320"] = [old["m8k320"]]  # read-only anchor, entirely measured in 058 and earlier
    source = g.OUT/"cluster"/job.PRIOR
    pilot = report.archive(list(anchors.values()))
    legacy = report58.controls(list(old.values()))
    data = defaultdict(list)
    for name,q in anchors.items():
        p = groups[name][0]
        aligned(p,q)
        for i in range(p.frames):
            data[name,i].extend(r for r in pilot[name,i] if r["arm"]=="pilot")
            data[name,i].extend(r for r in legacy[name,i] if r["arm"] in ("new","strict"))
    for q in g.panels():
        if q.name not in groups or q.name not in (*anchors,"g10","g50"):
            continue
        aligned(groups[q.name][0],q)
        for i in range(q.frames):
            rows = c.read(source,q,i,job.PRIOR)
            data[q.name,i].extend(r for r in rows if r["arm"] in ("flat","adapt_flat","adapt_wide","equal053","coupled","resumed","author"))
    for q in [next(job.grid57.ablations()),next(p for p in g.gaussian() if p.name=="g225" and p.kind=="gaussian")]:
        name = "ladder8" if q.name=="steps8" else q.name
        aligned(groups[name][0],q)
        for i in range(q.frames):
            rows = c.read(c.g.OUT/g.PRIOR,q,i,g.PRIOR)
            data[name,i].extend(r for r in rows if r["arm"] in (*report.LADDERS["steps8"],"joint"))
    for name,group in groups.items():
        p = group[0]
        if not p.archive:
            continue
        wanted = set(report.LADDERS["steps8"]) if name=="ladder8" else {"joint"} if name=="g225" else (
            {"coupled","equal053"} if name.startswith("g") else {"pilot","new","strict","flat"})
        if name in anchors:
            wanted.update({"adapt_wide","adapt_flat"} - set(p.grid))
        for i in range(p.frames):
            if not wanted.issubset(r["arm"] for r in data[name,i]):
                raise ValueError(f"Incomplete controls for {name}")
    print(sum(map(len,data.values())),"verified control decisions")
    return data


def comparisons(p,arms):
    order = ("author","joint","equal053","half053","coupled","resumed","pilot","sc","plain","once","fit","with_retry",
             "no_last","new","strict","flat","profile","always","adapt_wide","adapt_flat","adapt_split","adapt_guard","finite","guard")
    if set(arms)-set(order):
        raise ValueError("Unexpected comparison")
    return list(combinations([a for a in order if a in arms],2))


def analyse(dest,groups,cached,*,code,audit=False):
    tables = [[],[],[]]
    for name,group in groups.items():
        if audit and (name,0) not in cached:
            continue
        p = group[0]
        frames = []
        for i in range(p.frames):
            rows = list(cached.get((name,i),()))
            if not audit and name!="m8k320":
                for q in group:
                    rows.extend(c.read(dest,q,i,code))
            frames.append(rows)
        with patch.object(report,"compare",comparisons),patch.object(report,"metrics",report58.metrics):
            for table,rows in zip(tables,report.estimate(p,frames,draws=32 if audit else 2000),strict=True):
                table.extend(rows)
    if audit:
        print("Verified",len(tables[0]),"prior energy points")
        return
    out = dest/"analysis"
    out.mkdir(exist_ok=True)
    for name,table in zip(("nodes","thresholds","paired"),tables,strict=True):
        report.write(out/(name+".csv"),table)
        print(name,len(table))
