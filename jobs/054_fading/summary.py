"""Re-score saved reports and resample whole paired frames with open endpoints, following Job 048."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammainccinv, gammaincinv

import fading as f
from study import LEVELS, OUT, plan


def genie(m, miss=.05, expected_false=f.MAX_K):
    threshold = gammainccinv(m,expected_false/2.**100)
    return 10*np.log10((threshold/gammaincinv(m,miss)-1)/100)


def load(path, task):
    seed, public, points = task[:3]
    n = task[3] if len(task)>3 else f.N
    rows = json.loads(Path(path).read_text())
    expected = Counter((k,m,db,law,a) for k,m,db,law,arms in points for a in arms)
    if Counter((r["k"],r["m"],r["db"],r["law"],r["arm"]) for r in rows) != expected:
        raise ValueError(f"Missing or unexpected trials in {path}")
    for r in rows:
        if r.get("n",f.N)!=n:
            raise ValueError("Wrong length")
        k = r["k"]
        labels = f.words(seed,k)
        a = Counter(r.pop("action"))
        truth = Counter(labels)
        scores = ((truth-a).total(),(a-truth).total(),a.total(),sum(w not in a for w in labels))
        if scores != (r["miss"],r["false"],r["length"],r["membership"]) or (seed,public)!=(r["seed"],r["bank"]):
            raise ValueError(f"Wrong frame or score in {path}")
        if any(type(w) is not int or not 0 <= w < 1<<100 or a[w]!=1 for w in a) or len(a)>f.MAX_K:
            raise ValueError(f"Invalid 054 output in {path}")
        rate = r["arm"] in (*LEVELS,"paid","scatter")
        cap = 20 if rate or r["arm"] in ("long","crc20") else 12
        if rate and (not 0 <= r["spent"] <= 2560 or len(set(w>>85 for w in a))!=len(a)):
            raise ValueError("Check allocation or repeated prefix")
        limit = 32*r["calls"] if rate else f.BUDGET
        if not (0 < r["noise_ratio"] < np.inf and 0 <= r["tested"] <= limit and 0 <= r["estimate"] <= f.MAX_K
                and 0 < r["setup"] < np.inf and 0 < r["seconds"] < np.inf and np.isfinite(r["raw"])
                and sum(c for c,_ in r["rounds"]) == r["calls"] and 1 <= len(r["rounds"]) <= cap
                and (0 if r["veto"] else sum(l for _,l in r["rounds"])) == r["length"]):
            raise ValueError(f"Invalid receiver metadata in {path}")
        profile = {"shelf":"shelf","shelf18":"shelf","half":"half"}.get(r["arm"],"equal")
        sent = f.energies(profile)[[w>>85 for w in labels]].sum()
        if not np.isclose(r["sent"],sent,rtol=0,atol=1.e-10):
            raise ValueError(f"Unexpected energy in {path}")
        if r["arm"] in LEVELS:
            bins = [0,10924,16385,21846,f.P]
            r["levels"] = np.stack([np.histogram([w>>85 for w in words],bins)[0]
                                    for words in (labels,(truth-a).elements())])
    return rows


def node(r):
    k, l = r["k"],r["length"]
    common = dict(miss=r["miss"]/max(1,k),false=r["false"]/max(1,l),membership=r["membership"]/max(1,k),nonempty=l>0,
                  combined=r["membership"]/max(1,k)+r["false"]/max(1,l),any_false=r["false"]>0,
                  severe=k>0 and 2*r["miss"]>=k,length=l,length_mae=abs(l-k),energy=r["sent"]/max(1,k),
                  seconds=r["seconds"]+r["setup"],setup=r["setup"],calls=r["calls"])
    if "weakest" in r:
        common.update(weakest_missed=r["weakest"],shared_missed=r["collided"],first_correct=r["first_ok"])
    if "receiver" in r:
        return dict(common,raw_mae=abs(r["raw"]-k),count_mae=abs(r["estimate"]-k),noise_mae=abs(r["noise_ratio"]-1),
                    exhausted=r["exhausted"],tested=r["tested"],spent=r["spent"],veto=r["veto"],
                    wide=r.get("wide",0),added=r.get("added",0),review=len(r["extra"]),review_ok=r.get("review_ok",0),enabled=r.get("enabled",False),
                    skipped=r.get("skipped",0),passes=len(r["rounds"]),receiver_seconds=r["seconds"])
    if "lost_pilots" in r:
        return dict(common,pilot_miss=r["lost_pilots"]/k,noise_mae=None,raw_mae=None,exhausted=None)
    return dict(common,raw_mae=abs(r["raw"]-k),bias=r["raw"]-k,
                count_mae=abs(r["estimate"]-k),exact=r["estimate"]==k,noise_mae=abs(r["noise_ratio"]-1),
                gain_nmse=r["gain_nmse"],low=r["low"],collided=r["collided"],tested=r["tested"],
                exhausted=r.get("exhausted",r["tested"]==f.BUDGET),veto=r["veto"])


def crossing(grid, means, targets=(.05,.02)):
    """Last failed node. Keep missing endpoints infinite, including in paired differences."""
    x = np.asarray(grid)
    y = means-np.asarray(targets)
    y[np.abs(y)<1.e-14] = 0.
    last = np.where((y>0).any(2),np.arange(len(x)),-1).max(1)
    lo,hi = np.r_[x,-np.inf][last],np.r_[x,np.inf][last+1]
    i = np.flatnonzero((last>=0)&(last<len(x)-1))
    a,b = y[i,last[i]],y[i,last[i]+1]
    frac = np.divide(a,a-b,out=np.zeros_like(a),where=a>0).max(1)
    mid = np.full(len(last),np.nan)
    mid[i] = lo[i]+frac*(hi[i]-lo[i])
    return lo,mid,hi


def interval(lo,hi):
    return np.quantile(lo[1:],.025,method="lower"),np.quantile(hi[1:],.975,method="higher")


def endpoint(q, side):
    return np.where(np.isfinite(q[1]),q[1],q[side])


def report(name, a, b=None):
    if b is None:
        lo,mid,hi = a
        left,right = endpoint(a,0),endpoint(a,2)
    else:
        lo,mid,hi = a[0]-b[2],a[1]-b[1],a[2]-b[0]
        left,right = endpoint(a,0)-endpoint(b,2),endpoint(a,2)-endpoint(b,0)
    low,high = interval(lo,hi)
    l,h = interval(left,right)
    return dict(arm=name,db=mid[0],left=lo[0],right=hi[0],lo95=low,hi95=high,linear_lo=l,linear_hi=h,
                censored=int(np.sum(~np.isfinite(mid[1:]))))


def summarize(rows, dest, *, verbose=True):
    groups = defaultdict(dict)
    classes = defaultdict(list)
    for r in rows:
        key = r.get("n",f.N),r["k"],r["m"],r["law"]
        row = groups[key].setdefault(r["arm"],{}).setdefault(r["db"],{})
        if r["seed"] in row:
            raise ValueError("Repeated observation")
        row[r["seed"]] = node(r)
        if "levels" in r:
            classes[key,r["arm"],r["db"]].append(r["levels"])
    nodes, paired, thresholds = [], [], []
    for (uses,k,m,law),arms in sorted(groups.items()):
        base = next((a for a in ("final","axis","rate","half","paper") if a in arms),min(arms))
        ref = arms[base]
        seeds = sorted(next(iter(ref.values())))
        n = len(seeds)
        draw = np.random.default_rng(54077).multinomial(n,np.full(n,1/n),size=10000)
        w = np.insert(draw,0,1,axis=0)/n
        info = dict(uses=uses,k=k,m=m,law=law,frames=n)
        curves = defaultdict(dict)
        for arm,cells in sorted(arms.items()):
            grid = sorted(cells)
            rates = []
            for db in grid:
                if sorted(cells[db]) != seeds:
                    raise ValueError("Expected paired frame IDs")
                data = [cells[db][s] for s in seeds]
                vals = {key:[r[key] for r in data if r[key] is not None] for key in data[0]}
                stats = {key:np.mean(v) if v else None for key,v in vals.items()}
                qa = dict(**info,arm=arm,db=db)
                if ((uses,k,m,law),arm,db) in classes:
                    counts,lost = np.sum(classes[(uses,k,m,law),arm,db],axis=0)
                    for j,(c,h) in enumerate(zip(counts,lost),1):
                        stats[f"class{j}_miss"] = h/c if c else None
                extra = {}
                for stat in ("miss","combined","false"):
                    boot = w@np.asarray(vals[stat])
                    extra[stat+"_lo95"],extra[stat+"_hi95"] = interval(boot,boot)
                nodes.append(dict(**qa,**stats,**extra,p95=np.quantile(vals["seconds"],.95)))
                rates.append(np.stack((vals["miss"],vals["false"],vals["membership"],vals["combined"]),axis=1))
                if arm!=base and db in ref:
                    for stat in ("miss","false","combined"):
                        diff = w@(np.asarray(vals[stat])-[ref[db][s][stat] for s in seeds])
                        low,high = interval(diff,diff)
                        paired.append(dict(**qa,reference=base,metric=stat,diff=diff[0],lo95=low,hi95=high))
            if len(grid)>1:
                mean = (w@np.stack(rates,axis=1).reshape(n,-1)).reshape(len(w),len(grid),4)
                curves["joint"][arm] = crossing(grid,mean[:,:,:2])
                curves["membership10"][arm] = crossing(grid,mean[:,:,2:3],(.10,))
                curves["sum10"][arm] = crossing(grid,mean[:,:,3:],(.10,))
                curves["sum5"][arm] = crossing(grid,mean[:,:,3:],(.05,))
        for target,series in curves.items():
            for arm,q in series.items():
                thresholds.append(dict(**info,target=target,**report(arm,q)))
                if arm!=base and base in series:
                    thresholds.append(dict(**info,target=target,**report(arm+"-"+base,q,series[base])))
    dest.mkdir(exist_ok=True,parents=True)
    for name,table in (("nodes",nodes),("paired",paired),("thresholds",thresholds)):
        if table:
            with (dest/f"{name}.csv").open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=dict.fromkeys(k for row in table for k in row))
                writer.writeheader()
                writer.writerows(table)
    if not verbose:
        return nodes,paired,thresholds
    print(dest,len(rows),"calls",len(nodes),"nodes")
    for row in thresholds:
        print(row["k"],row["m"],row["law"],row["target"],row["arm"],*(round(row[x],3) for x in ("db","left","right","lo95","hi95")))


if __name__=="__main__":
    for panel in sys.argv[1:]:
        path = OUT/panel
        data = [r for task in plan(panel) for r in load(path/f"{task[0]}.json",task)]
        summarize(data,path)
    for m in (1,2,4,8):
        print(m,"single-user converse, cap only and 2% adjacent false constraint",round(genie(m),3),round(genie(m,.05,6.4),3))
