"""Run only the new decisions on PBS. Merge with the immutable old actions after retrieval."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import study55 as st
from common import score, s


def schedule(panels):
    if len({p.name for p in panels})!=len(panels):
        raise ValueError("Duplicate panel")
    for p in panels:
        if not 0<p.k<=320 or p.frames<1 or not p.grid:
            raise ValueError(p)
        if not p.real and st.design(p.key,"rule")==st.design(p.key,"fixed") and "fixed" in p.grid:
            raise ValueError("Identical controls scheduled twice")
        for arm,levels in p.grid.items():
            if not levels or len(levels)!=len(set(levels)) or not np.isfinite(levels).all():
                raise ValueError("Duplicate or empty energy grid")
            if (p.real and arm!="li") or (arm=="yan" and p.key!=st.SINGLE):
                raise ValueError("Unsupported scalar transfer")
        for i in range(p.frames):
            yield p,i


def validate(row,p,i):
    words = s.words(p.seeds(i)[0],p.k,p.key[0])
    action = row["action"]
    if len(set(action))!=len(action) or any(type(w)!=int or not 0<=w<2**p.key[0] for w in action):
        raise ValueError("Invalid or repeated report")
    if any(row[k]!=v for k,v in score(words,action).items()) or not 0<row["seconds"]<np.inf:
        raise ValueError("Report score or timing mismatch")
    if any(not 0<=row[k]<=p.k for k in ("first","eligible","detected","kept","selected") if k in row):
        raise ValueError("Impossible diagnostic")
    if row["arm"]=="li":
        if not p.k-row["miss"]<=row["selected"]<=row["kept"]<=row["detected"]<=row["candidates"]:
            raise ValueError("Li output contradicts shortlist")
        if p.real and row["eligible"]<row["kept"]:
            raise ValueError("Real shortlist bound violated")
    return row


def filename(directory,p,i):
    return directory/f"{p.name}-{i:03d}.json"


def read(path,p,i,code):
    item = json.loads(path.read_text())
    if (item["release"],item["panel"],item["index"],item["seed"],item["bank"])!=(code,p.name,i,*p.seeds(i)):
        raise ValueError(f"Wrong release or frame in {path}")
    rows = item["rows"]
    if sorted((r["arm"],r["db"]) for r in rows)!=sorted((a,d) for a,grid in p.grid.items() for d in grid):
        raise ValueError(f"Missing, repeated or unexpected decisions in {path}")
    return [validate(row,p,i) for row in rows]


def trial(directory,p,i,code):
    directory.mkdir(exist_ok=True,parents=True)
    dest = filename(directory,p,i)
    if dest.exists():
        read(dest,p,i,code)
        print("Verified",dest)
        return
    seed,public = p.seeds(i)
    rows = []
    with TemporaryDirectory(prefix="ura055-") as tmp:
        if {"fixed","rule","pilot"} & p.grid.keys():
            st.final54.pbs.build(tmp)
        if "li" in p.grid:
            import soft
            soft.build()
        if "yan" in p.grid:
            st.yan.gf64.build()
        for arm,levels in p.grid.items():
            t = perf_counter()
            b = st.bank(p,arm,public)
            setup = perf_counter()-t
            for db in levels:
                action,meta = st.decision(p,arm,b,seed,db)
                words = s.words(seed,p.k,p.key[0])
                r = dict(arm=arm,db=db,setup=setup,action=action,**score(words,action),**meta)
                rows.append(validate(r,p,i))
                print(p.name,i,arm,db,r["miss"],r["false"],round(r["seconds"],1),flush=True)
            del b
    item = dict(release=code,panel=p.name,index=i,seed=seed,bank=public,rows=rows)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(item,allow_nan=False))
    read(tmp,p,i,code)
    tmp.replace(dest)


def check(directory,panels,code):
    jobs = list(schedule(panels))
    missing = [idx for idx,(p,i) in enumerate(jobs,1) if not filename(directory,p,i).exists()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} of {len(jobs)} tasks. First indices {missing[:20]}")
    rows = {}
    for p,i in jobs:
        rows[p.name,i] = read(filename(directory,p,i),p,i,code)
    total = sum(map(len,rows.values()))
    print("Validated",len(jobs),"tasks,",total,"new decisions")
    manifest = dict(release=code,decisions=total,panels=[asdict(p) for p in panels])
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2))
    return rows


def plan(panels):
    # Order-of-magnitude CPU estimate using 054 timings and local 055 checks, not a wall-clock reservation.
    hours = 0.
    for p in panels:
        m = p.key[2]
        costs = {"li":4 if m<50 else 8, "yan":5, "pilot":max(3, .075*p.k if p.k<250 else .12*p.k)}
        costs["fixed"] = costs["rule"] = 40 if m==50 else 3 if m==1 else 5+p.k/32
        hours += p.frames*(6+sum(costs[a]*len(dbs) for a,dbs in p.grid.items()))/3600
        print(f"{p.name:12} {str(p.key):18} K={p.k:3} frames={p.frames:2}  "+", ".join(f"{a} x{len(v)}" for a,v in p.grid.items()))
    jobs = list(schedule(panels))
    print(len(jobs),"PBS tasks + one check,",sum(sum(map(len,p.grid.values())) for p,_ in jobs),
          "new decisions, roughly",round(hours,1),"single-core hours")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices="plan manifest run check merge audit smoke designs local".split())
    parser.add_argument("--release")
    parser.add_argument("--index",type=int,default=0)
    args = parser.parse_args()
    all_panels,model = list(st.panels()),st.release()
    code = sha256(model.encode()+Path(__file__).read_bytes()+(st.HERE/"curves.sh").read_bytes()).hexdigest()
    panels = [p for p in all_panels if not p.local]
    local = [p for p in all_panels if p.local]
    prior = st.OUT.parent/"local"/model
    directory = st.OUT/code
    if args.release is not None and args.release!=code:
        raise SystemExit("Job 055 sources changed since submission")
    if args.stage=="local":
        jobs = list(schedule(local))
        if not 0<=args.index<=len(jobs):
            raise SystemExit("Invalid local task")
        for j,(p,i) in enumerate(jobs,1):
            if not args.index or j==args.index:
                trial(prior,p,i,model)
    elif args.stage=="plan":
        plan(panels)
        print(directory)
    elif args.stage=="manifest":
        print(len(list(schedule(panels))),code)
    elif args.stage=="run":
        jobs = list(schedule(panels))
        if not args.release or not 1<=args.index<=len(jobs):
            raise SystemExit("Require release and one-based task index")
        trial(directory,*jobs[args.index-1],code)
    elif args.stage=="designs":
        with TemporaryDirectory() as tmp:
            st.final54.pbs.build(tmp)
            st.check_designs()
    elif args.stage=="smoke":
        with TemporaryDirectory() as tmp:
            p = st.Panel("smoke",st.ANCHOR,10,1,6091001,6092001,dict(rule=[-5.6],pilot=[-5.6],li=[-5.6]))
            for _ in range(2):
                trial(Path(tmp),p,0,code)
            check(Path(tmp),[p],code)
    elif args.stage=="check":
        check(directory,panels,code)
    else:
        import report55
        if args.stage=="audit":
            report55.preview(prior,all_panels,report55.archive(all_panels),check(prior,local,model))
        else:
            report55.merge(directory,all_panels,check(directory,panels,code)|check(prior,local,model))


if __name__=="__main__":
    main()
