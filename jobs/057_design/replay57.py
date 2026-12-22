"""Replay postprocessing on recorded receiver lists. Simulation truth enters only the score."""
from argparse import ArgumentParser
import json
from time import process_time

from study57 import OUT, design, tasks, validate, s, job, prev, prior
import repeat57


def arrays():
    import measure
    cases = {"confirm8":(-4.6,), "reliable320":(-4.,-3.6),"banks":(-4.1,),"repeat4":(2.6,)}
    results = []
    for name,grid in cases.items():
        bank = key = None
        for r in measure.archive(name):
            arm = r["arm"]
            if arm not in ("final","new","cert19") or r["db"] not in grid:
                continue
            plan = prev.design(r["service"],arm)
            if key!=(r["public"],plan):
                key = r["public"],plan
                bank = s.geometry(plan,r["public"])
            frame,truth,_ = s.transmit(plan,bank,r["seed"],r["k"],r["db"])
            start = process_time()
            more,calls,hits,total,n = repeat57.unclaimed(frame,r["action"],r["spent"])
            duration = process_time()-start
            if total>plan.allowance or len(set(r["action"]+more))!=len(r["action"])+len(more):
                raise ValueError("Review budget or duplicate")
            found = len(set(truth)&set(more))
            results.append(dict(panel=name,arm=arm,seed=r["seed"],db=r["db"],added=more,paired=n,found=found,
                                false=len(more)-found,seconds=duration,calls=calls,hits=hits,spent=total))
        print(name,len(results),sum(r["found"] for r in results),sum(r["false"] for r in results),flush=True)
    (OUT/"arrays.json").write_text(json.dumps(results,allow_nan=False))


def extend(task,rows,control=False,resume=False):
    seed,public,service,k,_ = task
    plan = design(service,"review")
    bank = s.geometry(plan,public)
    for r in rows:
        frame,truth,_ = s.transmit(plan,bank,seed,k,r["db"])
        start = process_time()
        more,calls,hits,spent,pairs = repeat57.unclaimed(frame,r["action"],r["spent"],control=control,resume=resume and bool(r["extra"]))
        duration = process_time()-start
        yield dict(seed=seed,db=r["db"],added=more,paired=pairs,calls=calls,hits=hits,total=spent,seconds=duration,
                   **prev.score(truth,r["action"]+more))


def replay(name,control=False,resume=False):
    dest = OUT/("control" if control else "resume" if resume else "pairs")/name
    dest.mkdir(parents=True,exist_ok=True)
    for task in tasks(name):
        path = dest/f"{task[0]}.json"
        if not path.exists():
            rows = validate(task,json.loads((OUT/name/path.name).read_text()))
            result = list(extend(task,rows,control,resume))
            path.with_suffix(".tmp").write_text(json.dumps(result,allow_nan=False))
            path.with_suffix(".tmp").replace(path)
            for r,row in zip(result,rows):
                if r["added"]:
                    print(name,r["seed"],r["db"],r["paired"],row["miss"]-r["miss"],r["false"]-row["false"],flush=True)


def yan(name):
    """055's parity-checked transfer with known K and noise on the fresh 300-user draws."""
    prior.yan.gf64.build()
    dest = OUT/name
    dest.mkdir(exist_ok=True)
    bank = None
    for seed,public,service,k,grid in tasks("scalar300" if name=="yan300" else "repeatcheck"):
        path = dest/f"{seed}.json"
        if path.exists():
            continue
        if bank is None or public!=last:
            bank = prior.yan.bank(public)
            last = public
        rows = []
        for db in grid["review"]:
            obs,truth = prior.yan.transmit(bank,seed,k,db)
            if truth!=s.words(seed,k,100):
                raise ValueError("Unmatched payloads")
            start = process_time()
            result,meta = prior.run(obs,arm="yan")
            seconds = process_time()-start
            action = list(result)
            rows.append(dict(seed=seed,public=public,service=service,k=k,db=db,arm="yan",action=action,
                             seconds=seconds,first=meta["history"][0][1],**prev.score(truth,action)))
        path.with_suffix(".tmp").write_text(json.dumps(rows,allow_nan=False,default=lambda x:x.item()))
        path.with_suffix(".tmp").replace(path)
        print(seed,round(sum(r["seconds"] for r in rows),2),flush=True)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("panels",nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--control",action="store_true",help="Give every eligible scalar list one ordinary extra pass")
    mode.add_argument("--resume",action="store_true",help="Allow cleanup after either kind of recovery")
    args = parser.parse_args()
    job.compare.build_worker()
    for name in args.panels:
        if name=="arrays":
            arrays()
        elif name in ("yan300","yancheck"):
            yan(name)
        else:
            replay(name,args.control,args.resume)
