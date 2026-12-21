"""Run the fixed candidate once on each archived Job 054 installation and frame. Keep the archive read-only."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json

import measure
import trials as t


def candidate(reference,arm="new"):
    seed,public,service,k,grids = reference
    grid = grids["final"]
    if arm=="lp":
        if service!="anchor":
            raise ValueError("The optimized table is for eight antennas only")
        if k>=250:
            grid = grid[:5]
    if service=="large":
        grid = (-13.75,-13.45,-13.15,-12.85,-12.55) if k==200 else (-13.5,-13.2,-12.9,-12.6,-12.3)
    return seed,public,service,k,grid,("ridge","group2_ridge") if arm=="fast" else (arm,)


def directory(arm):
    return t.OUT/("replay" if arm=="new" else f"replay_{arm}")


def matched(tasks,arms=("new",)):
    code = t.job.release()
    root = t.ROOT/"results/dec54_fading/cluster"/code
    rows = []
    for task in tasks:
        seed,public,service,k,grids = task
        for arm in arms:
            path = directory(arm)/f"{seed}.json"
            rows.extend(measure.validate(json.loads(path.read_text()),candidate(task,arm)))
        for r in t.job.read(root,task,code):
            if r["arm"] in ("final","paper"):
                r.update(public=public,service=service,**t.score(t.s.words(seed,k,100),r["action"]))
                rows.append(r)
    return rows


def selections():
    for (name,k),group in groupby(t.job.schedule(),key=lambda t:t[2:4]):
        yield name+str(k),list(group)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("panels",nargs="*")
    parser.add_argument("--read",action="store_true")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--arm",choices=("new","lp","fast"),default="new")
    args = parser.parse_args()
    panels = dict(selections())
    arm = args.arm
    folder = directory(arm)
    folder.mkdir(parents=True,exist_ok=True)
    for name in args.panels or panels:
        if (arm=="lp" and not name.startswith("anchor")) or (arm=="fast" and not name.startswith("large")):
            continue
        tasks = panels[name]
        if not args.read:
            with ProcessPoolExecutor(args.workers,initializer=t.job.compare.build_worker) as pool:
                for i,path in enumerate(pool.map(t.save,[(folder,candidate(task,arm)) for task in tasks])):
                    if i%5==0:
                        print(name,i+1,path,flush=True)
        rows = matched(tasks,(arm,))
        print(name,len(tasks),"frames per energy")
        if rows[0]["k"]:
            measure.compare(rows,.05 if rows[0]["m"]==50 else .10,"final")
        else:
            t.report(rows)
