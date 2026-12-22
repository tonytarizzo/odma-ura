"""Development checks on old frames. These seeds are excluded from the PBS confirmation."""
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
import json
import sys

import study57 as t
from risk import install


def trial(task):
    service,seed,public,weak,grid = task
    folder = t.OUT/"probes"
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/f"{service}-{seed}-{weak}.json"
    if path.exists():
        return
    plan = install(t.design(service,"rule"),(.5,.5),(weak,2-weak))
    bank = t.s.geometry(plan,public)
    rows = []
    for db in grid:
        frame,truth,_ = t.s.transmit(plan,bank,seed,320,db)
        out,meta = t.run(frame,receiver="056")
        rows.append(dict(seed=seed,public=public,k=320,service=service,db=db,weak=weak,action=list(out),
                         **t.prev.score(truth,list(out))))
    path.write_text(json.dumps(rows))
    print(path.name,[r["miss"] for r in rows],flush=True)


def tasks(name):
    if name=="four":
        return [(name,s,b,u,(2.,3.5)) for s,b,*_ in t.tasks("four320")[::2] for u in (.4,.425)]
    if name=="long":
        return [(name,s,b,.6,(-3.55,-3.25,-2.7)) for s,b,*_ in t.tasks("long320")[::2]]
    if name=="anchor":
        return [(name,s,b,.75,(-4.75,-4.6)) for s,b,*_ in t.prev.tasks("confirm8")[:12]]
    raise ValueError(name)


def read(name):
    rows = {}
    for _,s,public,u,grid in tasks(name):
        arm = {"four":"new_wide","long":"new_rule","anchor":"new"}[name]
        root = t.prev.OUT/"confirm8" if name=="anchor" else t.OUT/(name+"320")
        old = {r["db"]:r for r in json.loads((root/f"{s}.json").read_text()) if r["arm"]==arm}
        new = json.loads((t.OUT/"probes"/f"{name}-{s}-{u}.json").read_text())
        if tuple(r["db"] for r in new)!=grid:
            raise ValueError("Incomplete paired grid")
        for r in new:
            prior = old[r["db"]]
            for row in (prior,r):
                if (row["seed"],row["public"])!=(s,public) or t.prev.score(t.s.words(s,320,t.SERVICES[name][0]),row["action"])["combined"]!=row["combined"]:
                    raise ValueError("Unexpected paired score")
            rows.setdefault((u,r["db"]),[]).append((prior["combined"],r["combined"]))
    for (u,db),pairs in rows.items():
        a,b = map(mean,zip(*pairs))
        print(f"{name} {len(pairs)} frames {db:g} dB {arm} {a:.2%} vs split {u} {b:.2%}")


if __name__=="__main__":
    if sys.argv[1:]==["--read"]:
        for name in ("four","anchor","long"):
            read(name)
        sys.exit(0)
    with ProcessPoolExecutor(3,initializer=t.job.compare.build_worker) as pool:
        for name in sys.argv[1:]:
            list(pool.map(trial,tasks(name)))
