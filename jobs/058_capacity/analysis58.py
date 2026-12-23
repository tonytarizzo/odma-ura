"""Additional checks after curves.sh merge. Keep the submitted release and its comparison grid unchanged."""
from collections import Counter, defaultdict
import csv
import numpy as np

import grid58 as g
import cluster58
import cluster57 as c
import report57 as report
import arrays58 as arrays


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def audit(dest):
    panels = list(g.panels())
    hours, counts = Counter(), Counter()
    frames = defaultdict(dict)
    for p in panels:
        limits = {a:arrays.plan(p.key,a).allowance for a in p.grid} if p.kind in ("adaptive","array") else {}
        for i in range(p.frames):
            rows = c.read(dest,p,i,dest.name)
            index = {(r["arm"],r["db"]):r for r in rows}
            for (arm,x),r in index.items():
                if arm in limits and not (0<=r["spent"]<=limits[arm]+1e-8 and len(set(r["action"]))==r["length"]<=320):
                    raise ValueError("Bad array budget or returned list")
                if arm=="capped":
                    assert r["action"]==index["author",x]["action"][:p.k]
                    continue
                if arm=="resumed":
                    start = index["coupled",x]
                    threshold = .7*max(1.,start["raw"]-3.)
                    assert r["restarted"]==(start["raw"]>=40 and start["length"]<threshold)
                    assert not r["replaced"] or r["restarted"] and r["length"]>=threshold
                    assert r["replaced"] or r["action"]==start["action"]
                    assert r["seconds"]>=start["seconds"]
                    counts["restarts"] += int(r["restarted"])
                    counts["replacements"] += int(r["replaced"])
                if arm=="coupled" and ("resumed",x) in index:
                    continue
                hours[p.kind] += r["seconds"]/3600
                counts["initial"] += 1
            if p.name=="m8k320":
                frames[i].update(index)
    print("Search counts",dict(counts))
    print("Summed receiver seconds in hours, excluding shared passes",round(hours.total(),2),
          {k:round(v,2) for k,v in hours.items()})
    return frames


def detail(dest,frames):
    """Join the 320-device pilot on the same public books. Count misses on identical labels under either power table."""
    p = next(p for p in g.anchor() if p.name=="m8k320")
    controls = report.archive([p])
    classes = arrays.s.energy(arrays.plan(p.key,"new"))
    levels = np.unique(classes)
    strata, data = [], defaultdict(dict)
    for i in range(p.frames):
        seed,_ = p.seeds(i)
        words = arrays.s.words(seed,p.k,100)
        ids = np.array([w>>85 for w in words])
        old = controls[p.name,i]+c.read(c.g.OUT/g.PRIOR,p,i,g.PRIOR)
        rows = list(frames[i].values()) + [r for r in old if r["arm"] in ("new","pilot","strict")]
        for r in rows:
            x,arm = r["db"],r["arm"]
            batch = data[arm].setdefault(x,{})
            assert i not in batch
            batch[i] = c.score(p,i,r["action"])["combined"]
            if arm not in ("adapt_flat","adapt_wide") or x not in (-4.75,-3.6):
                continue
            recovered = set(r["action"])
            absent = np.array([w not in recovered for w in words])
            for j,level in enumerate(levels):
                group = classes[ids]==level
                strata.append(dict(frame=i,seed=seed,arm=arm,db=x,group=j+1,assigned=group.sum(),missed=absent[group].sum(),
                                   combined=batch[i],opening=r["opening"]))
    report.write(dest/"analysis"/"power_groups.csv",strata)
    for x in (-4.75,-3.6):
        for arm in ("adapt_flat","adapt_wide"):
            rows = [r for r in strata if r["db"]==x and r["arm"]==arm]
            rates = [sum(r["missed"] for r in rows if r["group"]==j)/sum(r["assigned"] for r in rows if r["group"]==j)
                     for j in range(1,len(levels)+1)]
            print(arm,x,"class misses (%)",np.round(np.array(rates)*100,2))
    # The deployment sweep has one frame per independent book.
    assert p.frames==len({p.seeds(i)[1] for i in range(p.frames)})
    rng = np.random.default_rng([570920,p.first])
    n = p.frames
    weights = np.vstack([np.ones(n)/n,(1-np.eye(n))/(n-1),rng.multinomial(n,np.full(n,1/n),size=2000)/n])
    check = {(r["arm"],r["test"]):r for f in (dest,c.g.OUT/g.PRIOR)
             for r in read(f/"analysis"/"thresholds.csv") if r["panel"]==p.name and (r["arm"]=="pilot")==(f!=dest)}
    stats = []
    for target in (10,2):
        required = {}
        for arm,grid in data.items():
            xs = sorted(grid)
            obs = np.array([[grid[x][i] for i in range(n)] for x in xs])
            q = report.summary.crossing(xs,(weights@obs.T)[:,:,None],(target/100,))
            required[arm] = q
            assert np.isclose(q[1][0],float(check[arm,f"sum{target:02d}"]["db"]))
        for base,arm in (("pilot","adapt_wide"),("pilot","adapt_flat"),("new","adapt_wide"),
                         ("flat","adapt_flat"),("strict","adapt_flat"),("adapt_flat","adapt_wide")):
            a,b = required[base],required[arm]
            gain = a[1]-b[1]
            loo = gain[1:n+1]
            assert np.isfinite(loo).all()
            # interval expects the observed estimate followed by bootstrap draws. Exclude the leave-one-out rows.
            draws = np.r_[0,n+1:len(gain)]
            low,high = report.summary.interval(*[(report.summary.endpoint(a,j)-report.summary.endpoint(b,2-j))[draws] for j in (0,2)])
            stats.append(dict(target=target,control=base,candidate=arm,saving=gain[0],low=low,high=high,
                              omit_min=loo.min(),omit_max=loo.max()))
    report.write(dest/"analysis"/"sensitivity.csv",stats)


def transfer(folder):
    """Repeat the 057 service comparison. Only four antennas and 128 bits have revised proposals."""
    db = {(r["panel"],r["arm"],r["test"]):float(r["db"]) for r in read(folder/"thresholds.csv") if r["status"]=="bracketed"}
    rows = []
    for r in read(c.g.OUT/g.PRIOR/"analysis"/"transfer.csv"):
        p,t = r["panel"],r["test"]
        full,limited = float(r["full"]),float(r["cap200"])
        revised,smaller = full,limited
        if p.startswith(("m4k","b128k")):
            ref = db[p,"fixed",t]
            assert np.isclose(ref,float(r["fixed"])) and np.isclose(ref-db[p,"finite",t],full)
            revised = ref-db[p,"guard",t]
            smaller = ref-db[p,"cap200" if p.startswith("m4k") else "limited",t]
        rows.append(dict(panel=p,test=t,prior320=full,revised320=revised,prior200=limited,revised200=smaller))
    report.write(folder/"transfer.csv",rows)
    for arm in ("prior320","revised320","prior200","revised200"):
        wins = []
        for test in ("sum10","sum02"):
            values = {r["panel"]:r[arm] for r in rows if r["test"]==test}
            wins.append({k for k,v in values.items() if v>0})
            print(test,arm,"wins",len(wins[-1]),len(values),"average dB",round(np.mean(list(values.values())),3))
        print(arm,"wins on both targets",len(set.intersection(*wins)))


if __name__=="__main__":
    dest = g.OUT/"cluster"/cluster58.release()
    detail(dest,audit(dest))
    transfer(dest/"analysis")
