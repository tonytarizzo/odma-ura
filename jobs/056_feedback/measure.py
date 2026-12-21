"""Check saved decisions and resample paired public installations, keeping their frames together."""
from collections import Counter
import json

import numpy as np

import trials as t
from reliability import allowance


def validate(rows,task):
    seed,public,service,k,grid,arms = task
    if arms==("paper",):
        t.job.compare.check(rows,seed,public,[(3200,k,50,x,"rayleigh",arms) for x in grid])
    if Counter((r["arm"],r["db"]) for r in rows)!=Counter(t.cases(grid,arms)):
        raise ValueError("Missing, repeated or unexpected decision")
    for r in rows:
        arm = r["arm"]
        p = t.design(service,arm)
        if (r["seed"],r["public"],r["service"],r["k"],r["m"])!=(seed,public,service,k,p.service.m):
            raise ValueError("Experiment identity mismatch")
        out = r["action"]
        if len(out)>320 or len(set(out))!=len(out) or any(type(w)!=int or not 0<=w<1<<p.service.bits for w in out):
            raise ValueError("Invalid returned list")
        truth = t.s.words(seed,k,p.service.bits)
        old = out
        if "terminal" in r:
            added = r["terminal"]
            old = out[:len(out)-len(added)]
            placements = {w>>p.payload for w in old}
            new = {w>>p.payload for w in added}
            if (old+added!=out or len(new)!=len(added) or new&placements or
                    list(r["rounds"][-1])!=[r["final_calls"],len(added)] or not 0<=r["final_calls"]<=512 or
                    (r["final_calls"] and not 16<=len(old)<320)):
                raise ValueError("Invalid unclaimed placement review")
        if any(r[key]!=value for key,value in t.score(truth,out).items()):
            raise ValueError("Bad saved score")
        if arm=="paper":
            continue
        extra = r["extra"]
        masks = [w>>p.payload for w in old[:len(old)-len(extra)]]
        shared = {w>>p.payload for w in extra}
        if (len(set(masks))!=len(masks) or len(shared)!=len(extra) or not shared<=set(masks) or
                (extra and (len(masks)<64 or old[-len(extra):]!=extra))):
            raise ValueError("Invalid shared-placement review")
        tight = arm in ("short","ordered_short","strict","strict4","stage") or p.r>18
        limit = allowance(p,.02) if tight else p.allowance
        wide,width = r["wide"],256 if arm=="width" else 128
        if not (0<=wide<=min(r["calls"],32768//width) and wide*width%256==0 and 0<=r["added"]<=wide*width//256 and
                0<=r["spent"]<=limit+1e-10 and 0<=r["tested"]<=32*r["calls"]+(width-32)*wide):
            raise ValueError("Verification accounting failed")
        if not (1<=len(r["rounds"])<=p.passes+1+int("terminal" in r) and sum(n for n,_ in r["rounds"])==r["calls"] and
                all(0<=n<=c for c,n in r["rounds"]) and (not out if r["veto"] else sum(n for _,n in r["rounds"])==len(out))):
            raise ValueError("Receiver pass count mismatch")
        ratio = 2*p.service.bits*10**(r["db"]/10)*r["vhat"]
        if not (0<r["seconds"]<np.inf and 0<r["noise_ratio"]<np.inf and np.isfinite(r["raw"]) and
                np.isclose(ratio,r["noise_ratio"]) and int(np.clip(np.rint(r["raw"]),0,320))==r["estimate"]):
            raise ValueError("Invalid meter or runtime")
    return rows


def archive(name):
    tasks = t.tasks(name)
    files = {int(path.stem):path for path in (t.OUT/name).glob("*.json")}
    if set(files)!={task[0] for task in tasks}:
        raise ValueError(f"{name} has {len(files)} files for {len(tasks)} expected seeds")
    return [r for task in tasks for r in validate(json.loads(files[task[0]].read_text()),task)]


def curves(rows,target=.1):
    """Grid means and paired resamples. Retain unbracketed endpoints as open, including in differences."""
    keys = sorted(set((r["seed"],r["public"]) for r in rows),key=lambda k:(k[1],k[0]))
    if len({(r["k"],r["service"]) for r in rows})!=1:
        raise ValueError("One fixed load and service required per contrast")
    counts = Counter(public for seed,public in keys)
    if len(set(counts.values()))!=1 or len({seed for seed,_ in keys})!=len(keys):
        raise ValueError("Expected equal replication and independent draws across installations")
    n = len(counts)
    pick = np.random.default_rng(56420).integers(n,size=(4000,n))
    result = {}
    for a in sorted(set(r["arm"] for r in rows)):
        subset = [r for r in rows if r["arm"]==a]
        grid = sorted(set(r["db"] for r in subset))
        data = {(r["seed"],r["public"],r["db"]):r["combined"] for r in subset}
        if len(data)!=len(subset) or len(data)!=len(grid)*len(keys):
            raise ValueError("Unpaired curves")
        scores = np.array([[data[(*key,x)] for x in grid] for key in keys])
        banks = scores.reshape(n,-1,len(grid)).mean(1)
        samples = np.vstack((banks.mean(0),banks[pick].mean(1)))
        lo,mid,hi = t.job.summary.crossing(grid,samples[:,:,None],(target,))
        result[a] = (np.array(grid),samples[0],lo,mid,hi)
    return result


def compare(rows,target,base):
    result = curves(rows,target)
    _,_,lo,mid,hi = result[base]
    print("target",target,"reference",base,"dB, gain, missing resamples, paired interval, grid-aware interval")
    for a,(_,_,l,m,h) in result.items():
        if a==base:
            print(a,round(m[0],3),"reference")
            continue
        diff = mid-m
        lower = np.where(np.isfinite(mid),mid,lo)-np.where(np.isfinite(m),m,h)
        upper = np.where(np.isfinite(mid),mid,hi)-np.where(np.isfinite(m),m,l)
        print(a,*np.round([m[0],diff[0],np.mean(~np.isfinite(diff[1:])),*t.job.summary.interval(lower,upper),
                           *t.job.summary.interval(lo-h,hi-l)],3))


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("names",nargs="*")
    parser.add_argument("--base",default="final")
    parser.add_argument("--target",type=float,default=.10)
    args = parser.parse_args()
    if not args.names:
        print(sum(len(archive(name)) for name,*_ in t.panels()),"verified decisions")
    else:
        rows = [r for name in args.names for r in archive(name)]
        t.report(rows)
        compare(rows,args.target,args.base)
