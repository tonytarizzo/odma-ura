"""Job 057. Validate complete action lists against the frozen grid before producing any crossings."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import grid57 as g
import study57 as t


def release():
    digest = sha256()
    paths = [g.ROOT/"uv.lock",g.ROOT/"pyproject.toml"]
    for parent in ("framework","baselines","src","benchmarks"):
        paths.extend((g.ROOT/parent).rglob("*.py"))
    for folder in g.HERE.parent.glob("0[345][0-9]_*"):
        if 37<=int(folder.name[:3])<=57:
            paths.extend(p for p in folder.iterdir() if p.suffix in (".py",".cpp",".h") and not p.name.startswith("test_"))
    skip = {"group_results.py","recover55.py","analyse56.py","report55.py","graphs55.py","report57.py","plots57.py"}
    for p in sorted(paths+[g.HERE/"curves.sh"]):
        if p.name in skip:
            continue
        digest.update(str(p.relative_to(g.ROOT)).encode()+b"\0"+sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def grid(p):
    result = dict(p.grid)
    if "joint" in result:
        for name in ("primary","retry")+(("signs","reopen") if "peel" in result else ()):
            result[name] = result["joint"]
    if "author" in result:
        result["capped"] = result["author"]
    if "pair" in result:
        for name in ("scalar_base","review","pairs_only"):
            result[name] = result["pair"]
    if p.name.startswith("steps"):
        result.update(no_last=result["new"],with_retry=result["new"])
        if "no_retry" in result:
            result["fit"] = result["no_retry"]
        if "one_fit" in result:
            result["once"] = result["one_fit"]
    return result


def seconds(p):
    # Single-thread planning estimates, including rejected trials. Timings on the cluster vary.
    m = p.key[2]
    load = .35+.65*p.k/320
    if p.kind=="gaussian":
        unit = 4 if p.k<100 else 11 if p.k<225 else 26 if p.k<300 else 42
        return 12+sum(len(xs)*unit*(.55 if a=="dec38" else 1) for a,xs in p.grid.items())
    if p.kind=="author":
        return 6+len(p.grid["author"])*(3 if p.k<150 else 7)
    total = 9
    for a,xs in p.grid.items():
        sec = {1:4,4:15,8:22,12:21,16:27,50:55}[m]*load
        if a=="pilot":
            sec = (9 if m==50 else 21)*load
        if a=="li":
            sec = {1:2,4:5,8:8,12:14,16:25,50:32}[m]
        if a=="li" and m==50 and p.k>=250:
            sec = 200 if p.k>=300 else 100
        if a=="yan":
            sec = 3
        if a=="shared":
            sec = 24*load
        total += sec*len(xs)
    return total


def schedule():
    panels = [*g.gaussian(),*g.scalar(),*g.anchor(),*g.arrays(),*g.ablations()]
    seen,ids = set(),{}
    for p in panels:
        if not p.grid or not 0<=p.k<=320 or p.frames%p.repeats or p.frames<1:
            raise ValueError(p.name)
        family = (p.name,p.kind)
        if family in seen:
            raise ValueError(f"Duplicate task family {family}")
        seen.add(family)
        identity = p.key,p.k,p.frames,p.first,p.public,p.repeats
        if ids.setdefault(p.name,identity)!=identity:
            raise ValueError("Mismatched pairing")
        if any(not len(xs) or not np.isfinite(xs).all() or not np.all(np.diff(xs)>0) for xs in p.grid.values()):
            raise ValueError(f"Invalid grid for {family}")
        group = 4 if seconds(p)<125 else 2 if seconds(p)<420 else 1
        for j in range(0,p.frames,group):
            yield p,tuple(range(j,min(p.frames,j+group)))


def path(dest,p,i):
    return dest/f"{p.kind}-{p.name}-{i:03d}.json"


def score(p,i,labels):
    if any(type(w)!=int or not 0<=w<1<<p.key[0] for w in labels):
        raise ValueError("Invalid output label")
    seed,_ = p.seeds(i)
    truth = t.s.words(seed,p.k,p.key[0])
    out,sent = Counter(labels),Counter(truth)
    miss = sum(w not in out for w in truth)
    false = (out-sent).total()
    return dict(miss=miss,copies=(sent-out).total(),false=false,length=len(labels),
                combined=miss/max(1,p.k)+false/max(1,len(labels)))


def validate(obj,p,i,code):
    seed,bank = p.seeds(i)
    if (obj["release"],obj["panel"],obj["kind"],obj["i"],obj["seed"],obj["bank"])!=(code,p.name,p.kind,i,seed,bank):
        raise ValueError("Different release or observation")
    rows = obj["rows"]
    if Counter((r["arm"],r["db"]) for r in rows)!=Counter((a,x) for a,xs in grid(p).items() for x in xs):
        raise ValueError("Missing, extra or repeated decision")
    for r in rows:
        if any(r[a]!=v for a,v in score(p,i,r["action"]).items()):
            raise ValueError("Saved score differs from the complete output list")
        if r["arm"] in p.grid and not 0<r["seconds"]<np.inf:
            raise ValueError("Missing timing")
        if not 0<r.get("noise",1)<np.inf or not np.isfinite(r.get("raw",0)):
            raise ValueError("Invalid noise or activity estimate")
    return rows


def read(dest,p,i,code):
    return validate(json.loads(path(dest,p,i).read_text()),p,i,code)


def trial(dest,p,i,code):
    dest.mkdir(parents=True,exist_ok=True)
    file = path(dest,p,i)
    if file.exists():
        return read(dest,p,i,code)
    seed,bank = p.seeds(i)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        if p.kind in ("author","gaussian"):
            target = tmp/"result.json"
            subprocess.run([sys.executable,str(g.HERE/"gmac57.py"),target],text=True,input=json.dumps([asdict(p),seed]),check=True)
            raw = json.loads(target.read_text())
        else:
            from receiver57 import evaluate
            raw = list(evaluate(p,i,tmp))
    rows = [dict(arm=a,db=db,action=labels,seconds=duration,**score(p,i,labels),**diag) for a,db,labels,duration,diag in raw]
    obj = dict(release=code,panel=p.name,kind=p.kind,i=i,seed=seed,bank=bank,rows=rows)
    data = json.dumps(obj,allow_nan=False,default=lambda x:x.item())
    validate(json.loads(data),p,i,code)
    staging = file.with_suffix(".tmp")
    staging.write_text(data)
    staging.replace(file)
    print(file.name,len(rows),"decisions",round(sum(r["seconds"] for r in rows if r["arm"] in p.grid),1),"receiver seconds")
    return rows


def check(dest,jobs,code):
    expected = {path(dest,p,i) for p,indices in jobs for i in indices}
    files = set(dest.glob("*.json"))
    if expected!=files:
        missing = [j for j,(p,indices) in enumerate(jobs,1) if any(path(dest,p,i) not in files for i in indices)]
        raise ValueError(f"Missing {len(expected-files)} files in PBS indices {missing}, unexpected {len(files-expected)}")
    count = sum(len(read(dest,p,i,code)) for p,indices in jobs for i in indices)
    print(len(jobs),"complete tasks,",len(files),"frame records,",count,"verified decisions")


def plan(jobs):
    total = sum(seconds(p)*len(ids) for p,ids in jobs)
    for kind in ("gaussian","author","real","array"):
        chunk = [(p,len(ids)) for p,ids in jobs if p.kind==kind]
        print(kind,len(chunk),"tasks",round(sum(seconds(p)*n for p,n in chunk)/3600,1),"estimated CPU hours")
    print(len(jobs),"PBS tasks,",sum(len(ids)*sum(map(len,p.grid.values())) for p,ids in jobs),"direct evaluations,",
          sum(len(ids)*sum(map(len,grid(p).values())) for p,ids in jobs),"lists including shared stages")
    print(round(total/3600,1),"estimated CPU hours, longest estimated task",round(max(seconds(p)*len(i) for p,i in jobs)/60,1),"min")


def smoke():
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        panels = []
        for p in schedule():
            p = p[0]
            if p.name in ("g0","g50","s0","s10","steps8","steps50","g250","m8k0","m50k200","b128k320") and p.name not in [q.name for q in panels if q.kind==p.kind]:
                from dataclasses import replace
                grid0 = {a:(xs[len(xs)//2],) for a,xs in p.grid.items()}
                panels.append(replace(p,frames=1,k=p.k if p.kind=="author" else min(10,p.k),grid=grid0,
                                      first=88800000+p.k,public=88800000+p.k,repeats=1))
        for p in panels:
            trial(dest,p,0,"smoke")
        check(dest,[(p,(0,)) for p in panels],"smoke")


def main():
    parser = ArgumentParser()
    parser.add_argument("stage",choices="plan manifest smoke run check audit merge".split())
    parser.add_argument("--release")
    parser.add_argument("--index",type=int)
    args = parser.parse_args()
    jobs,code = list(schedule()),release()
    if args.release is not None and args.release!=code:
        raise ValueError("Job 057 sources changed after submission")
    dest = g.OUT/code
    if args.stage=="manifest":
        print(len(jobs),code)
    elif args.stage=="plan":
        plan(jobs)
        print(dest)
    elif args.stage=="run":
        if not args.release or not args.index or not 1<=args.index<=len(jobs):
            parser.error("Require the submitted release and one-based index")
        p,indices = jobs[args.index-1]
        for i in indices:
            trial(dest,p,i,code)
    elif args.stage=="smoke":
        smoke()
    else:
        if args.stage!="audit":
            check(dest,jobs,code)
        if args.stage!="check":
            import report57
            report57.merge(dest,jobs,code,audit=args.stage=="audit")


if __name__=="__main__":
    main()
