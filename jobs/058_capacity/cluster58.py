"""Job 058. Preserve the completed 057 observation and scoring contract."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import grid58 as g
import cluster57 as c


def release():
    if c.release()!=g.PRIOR:
        raise ValueError("Receiver sources differ from Job 057. Check the checkout before pairing.")
    digest = sha256(g.PRIOR.encode())
    for name in ("grid58.py","arrays58.py","real58.py","gm58.py","reweight58.py","cluster58.py","curves.sh",
                 "pair58.py","adaptive58.py","../057_design/readback/scalar.py"):
        digest.update(name.encode()+b"\0"+sha256((g.HERE/name).read_bytes()).digest())
    return digest.hexdigest()


def schedule():
    identities,arms,files = {},{},set()
    for p,indices in g.jobs():
        if not p.grid or not 0<=p.k<=320 or p.frames%p.repeats or p.frames<1:
            raise ValueError(p.name)
        if indices[0]==0:
            key = p.key,p.k,p.frames,p.first,p.public,p.repeats,p.archive
            if identities.setdefault(p.name,key)!=key:
                raise ValueError("Mismatched frame pairing")
            used = arms.setdefault(p.name,set())
            if used.intersection(c.grid(p)):
                raise ValueError("Repeated receiver")
            used.update(c.grid(p))
            if any(not len(xs) or not np.isfinite(xs).all() or not np.all(np.diff(xs)>0) for xs in p.grid.values()):
                raise ValueError("Invalid energy grid")
        for i in indices:
            name = c.path(g.OUT,p,i)
            if name in files:
                raise ValueError("Duplicate file")
            files.add(name)
        yield p,indices


def trial(dest,p,indices,code):
    dest.mkdir(parents=True,exist_ok=True)
    todo = []
    for i in indices:
        if c.path(dest,p,i).exists():
            c.read(dest,p,i,code)
        else:
            todo.append(i)
    if not todo:
        return
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        if p.kind in ("array","adaptive"):
            import arrays58 as a
            a.t.job.pbs.build(tmp)
            if set(p.grid)&{"strict","flat19"}:
                a.soft.build()
            results = (list(a.evaluate(p,i)) for i in todo)
        else:
            target = tmp/"result.json"
            subprocess.run([sys.executable,str(g.HERE/"real58.py"),target],input=json.dumps([asdict(p),todo]),text=True,check=True)
            results = json.loads(target.read_text())
        for i,rows in zip(todo,results,strict=True):
            seed,bank = p.seeds(i)
            for r in rows:
                r.update(c.score(p,i,r["action"]))
            obj = dict(release=code,panel=p.name,kind=p.kind,i=i,seed=seed,bank=bank,rows=rows)
            data = json.dumps(obj,allow_nan=False,default=lambda v:v.item())
            c.validate(json.loads(data),p,i,code)
            path = c.path(dest,p,i)
            stage = path.with_suffix(".tmp")
            stage.write_text(data)
            stage.replace(path)
            print(path.name,len(rows),"decisions")


def smoke():
    tests = []
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        for p in g.panels():
            if p.name not in ("g0","g100","s0","s10check","confirm8","m8k320","b128k320","m4k320","m4k100"):
                continue
            grid = {a:(xs[-1],) for a,xs in p.grid.items()}
            k = {"g100":100,"m8k320":80}.get(p.name,min(10,p.k))
            q = replace(p,k=k,grid=grid,frames=1,repeats=1,archive="")
            trial(dest,q,[0],"smoke")
            tests.append((q,[0]))
        c.check(dest,tests,"smoke")
        from unittest.mock import patch
        import report58
        with patch.object(g,"panels",lambda:[p for p,_ in tests]):
            report58.merge(dest,"smoke")


def main():
    cli = ArgumentParser()
    cli.add_argument("stage",choices="plan manifest smoke run check audit merge".split())
    cli.add_argument("--release")
    cli.add_argument("--index",type=int)
    args = cli.parse_args()
    jobs,code = list(schedule()),release()
    if args.release and args.release!=code:
        raise ValueError("Job 058 sources changed after submission")
    dest = g.OUT/"cluster"/code
    if args.stage=="manifest":
        print(len(jobs),code)
    elif args.stage=="plan":
        for kind in ("compact","shelf","array","coupled","adaptive"):
            chunk = [(p,len(ids)) for p,ids in jobs if p.kind==kind]
            print(kind,len(chunk),"tasks",round(sum(g.cost(p)*n for p,n in chunk)/3600,1),"estimated CPU hours")
        first = sum(len(ids)*sum(len(xs) for a,xs in p.grid.items() if a!="resumed") for p,ids in jobs)
        paired = sum(len(ids)*len(p.grid.get("resumed",())) for p,ids in jobs)
        print(len(jobs),"tasks,",sum(len(ids) for p,ids in jobs),"records,",first,"first passes,",paired,"restart comparisons,",
              round(sum(g.cost(p)*len(ids) for p,ids in jobs)/3600,1),"estimated CPU hours")
        print(dest)
    elif args.stage=="run":
        if not args.release or not args.index or not 1<=args.index<=len(jobs):
            cli.error("Require submitted release and one-based job index")
        trial(dest,*jobs[args.index-1],code)
    elif args.stage=="smoke":
        smoke()
    else:
        if args.stage!="audit":
            c.check(dest,jobs,code)
        if args.stage!="check":
            import report58
            report58.merge(dest,code,audit=args.stage=="audit")


if __name__=="__main__":
    main()
