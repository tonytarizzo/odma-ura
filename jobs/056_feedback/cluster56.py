"""Independent confirmation on reused installations. Every frame pairs all its energies and receivers."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import measure
import trials as t


def panels():
    # name, service, load, public installations, draws per installation, target, grids by receiver
    grid = (-4.86,-4.74,-4.62,-4.50,-4.38,-4.26)
    yield "opening","anchor",320,12,4,.10,dict(final=grid,new=grid,lp=grid,cert19=grid[1:])
    yield "reliability","anchor",320,12,4,.02,dict(final=(-3.9,-3.7,-3.5,-3.3,-3.1),cert19=(-4.3,-4.1,-3.9,-3.7))
    grid = (-13.2,-13.05,-12.9,-12.75,-12.6)
    yield "large","large",300,8,3,.05,dict(final=(-12.9,-12.6,-12.4,-12.2,-12.),ridge=grid,group2_ridge=grid)


def schedule(spec):
    jobs = []
    for j,(name,service,k,banks,reps,target,grid) in enumerate(spec):
        if not (0<k<=320 and banks>0 and reps>0 and 0<target<1):
            raise ValueError("Invalid panel")
        if "final" not in grid or len(grid)<2 or any(len(x)<2 or not np.all(np.diff(x)>0) or not np.isfinite(x).all() for x in grid.values()):
            raise ValueError("Unpaired controls")
        for b in range(banks):
            for i in range(reps):
                seed = 56600000+10000*j+b*reps+i
                jobs.append((name,(seed,56700000+b,service,k,grid,tuple(grid))))
    if len({task[0] for _,task in jobs})!=len(jobs) or len(set(p[0] for p in spec))!=len(spec):
        raise ValueError("Repeated seeds or panel names")
    return jobs


def release():
    here = Path(__file__).resolve().parent
    digest = sha256(t.job.release().encode())
    for filename in ("cluster56.py","curves.sh","trials.py","feedback.py","measure.py","results56.py","moment.py","terminal.py","reliability.py",
                     "screen.py","shape.py","scramble.py","../055_comparisons/soft.py","../055_comparisons/common.py"):
        digest.update(sha256((here/filename).read_bytes()).digest())
    return digest.hexdigest()


def contract(task):
    return {a:json.loads(json.dumps(asdict(t.design(task[2],a)))) for a in task[-1]}


def read(path,name,task,code):
    obj = json.loads(path.read_text())
    if (obj["release"],obj["panel"],obj["designs"])!=(code,name,contract(task)):
        raise ValueError(f"Different receiver, panel or codebook in {path}")
    return measure.validate(obj["rows"],task)


def trial(dest,name,task,code):
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/f"{task[0]}.json"
    if path.exists():
        read(path,name,task,code)
        print("Verified existing task",path)
        return
    with TemporaryDirectory(prefix="ura056-") as tmp:
        t.job.pbs.build(tmp)
        import soft
        soft.build()
        rows = t.simulate(task)
    obj = dict(release=code,panel=name,designs=contract(task),rows=rows)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(obj,allow_nan=False,default=lambda x:x.item()))
    read(staging,name,task,code)
    staging.replace(path)
    print(name,path,len(rows),"decisions",round(sum(r["seconds"] for r in rows),1),"receiver seconds")


def check(dest,jobs,code):
    files = {p.name for p in dest.glob("*.json")}
    expected = {f"{task[0]}.json" for _,task in jobs}
    if expected!=files:
        raise ValueError(f"Missing {len(expected-files)} files, unexpected {len(files-expected)}")
    groups = {}
    for name,task in jobs:
        group = groups.setdefault(name,[])
        group.extend(read(dest/f"{task[0]}.json",name,task,code))
    print(len(jobs),"complete tasks,",sum(map(len,groups.values())),"verified decisions")
    return groups


def plan(spec,jobs):
    total = 0
    seconds = 0
    for name,service,k,banks,reps,target,grid in spec:
        n = banks*reps*sum(map(len,grid.values()))
        total += n
        seconds += n*(45 if service=="large" else 18)+banks*reps*6
        print(name,service,k,"devices,",banks,"installations x",reps,"draws,",n,"decisions, target",target,grid)
    print(len(jobs),"array tasks + one check,",total,"decisions, roughly",round(seconds/3600,1),"single-core hours")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices="plan manifest smoke run check merge".split())
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--release")
    args = parser.parse_args()
    spec = list(panels())
    jobs = schedule(spec)
    code = release()
    dest = t.OUT/"cluster"/code
    if args.release is not None and args.release!=code:
        raise SystemExit("Job 056 sources changed since submission")
    if args.stage=="plan":
        plan(spec,jobs)
        print(dest)
    elif args.stage=="manifest":
        print(len(jobs),code)
    elif args.stage=="run":
        if not args.release or not 1<=args.index<=len(jobs):
            raise SystemExit("Require release and one-based task index")
        trial(dest,*jobs[args.index-1],code)
    elif args.stage=="smoke":
        with TemporaryDirectory() as tmp:
            grid = dict(final=(-4.5,),new=(-4.5,),cert19=(-4.6,),lp=(-4.5,))
            test = ("smoke",(56599000,56599999,"anchor",25,grid,tuple(grid)))
            for _ in range(2):
                trial(Path(tmp),*test,code)
            check(Path(tmp),[test],code)
    else:
        groups = check(dest,jobs,code)
        if args.stage=="merge":
            from results56 import tables
            tables({name:(groups[name],target) for name,_,_,_,_,target,_ in spec},dest)
            for name,_,_,_,_,target,_ in spec:
                print(name)
                t.report(groups[name])
                measure.compare(groups[name],target,"final")


if __name__=="__main__":
    main()
