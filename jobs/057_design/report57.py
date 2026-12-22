"""Validate paired controls, retain open endpoints, and resample whole public banks together."""
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import cluster57 as c
import study57 as t
import cluster55 as old
import report55
import replay
import measure

st = t.prior
summary = t.job.summary


def prior55(q,i,model,code):
    src = st.OUT.parent/"local"/model if q.local else st.OUT/code
    file = old.filename(src,q,i)
    if q.name!="m50k200" or file.exists():
        return old.read(file,q,i,model if q.local else code)
    # Six interrupted frames in 055. Keep only the common Li energies, as in recover55.
    local = st.OUT.parent/"local-recovery"/code
    rest = replace(q,grid={a:x for a,x in q.grid.items() if a!="li"})
    name = "li" if old.filename(local/"li",q,i).exists() else "upper"
    part = replace(q,grid={"li":q.grid["li"][1 if name=="li" else 2:]})
    return old.read(old.filename(local/"others",rest,i),rest,i,code)+old.read(old.filename(local/name,part,i),part,i,code)


def archive(panels):
    model = st.release()
    code = sha256(model.encode()+Path(old.__file__).read_bytes()+(st.HERE/"curves.sh").read_bytes()).hexdigest()
    prior = {p.name:p for p in st.panels()}
    tasks = dict(replay.selections())
    result = {}
    for p in panels:
        if not p.archive:
            continue
        q = prior[p.archive]
        if (p.key,p.k,p.frames)!=(q.key,q.k,q.frames):
            raise ValueError("Archived service mismatch")
        template = None
        for i in range(p.frames):
            if p.seeds(i)!=q.seeds(i):
                raise ValueError("Archived frame mismatch")
            rows = list(report55.controls(q,i))
            rows.extend(r for r in prior55(q,i,model,code) if q.name!="m50k200" or r["arm"]!="li" or r["db"]>=-10)
            if q.name.startswith("load"):
                task = tasks[f"anchor{p.k}"][i]
                if task[:2]!=p.seeds(i):
                    raise ValueError("056 replay mismatch")
                data = json.loads((replay.directory("new")/f"{task[0]}.json").read_text())
                rows.extend(measure.validate(data,replay.candidate(task)))
                data = json.loads((replay.directory("lp")/f"{task[0]}.json").read_text())
                rows.extend(measure.validate(data,replay.candidate(task,"lp")))
            keys = {(r["arm"],r["db"]) for r in rows}
            overlap = [(a,x) for a,x in keys if x in c.grid(p).get(a,())]
            if (template is not None and keys!=template) or len(rows)!=len(keys) or overlap:
                raise ValueError((p.name,i,"Inconsistent or overlapping archived grid",overlap))
            template = keys
            result[p.name,i] = rows
    print("Verified",sum(map(len,result.values())),"prior decisions across",len(result),"paired frames")
    return result


def targets(p):
    if not p.k:
        return {}
    if p.name.startswith("g"):
        return {"miss05":(("miss",),(.05,)), "service":(("copies","false"),(.05,.02)),
                "sum10":(("combined",),(.10,)), "sum02":(("combined",),(.02,))}
    return {f"sum{n:02d}":(("combined",),(n/100,)) for n in ((10,5,2) if p.key[2]==50 else (10,2))}


LADDERS = {
    "steps8":("sc","plain","once","fit","with_retry","no_last","new"),
    "steps50":("sc","plain","screen","fit","with_retry","no_last","new","ridge","shared"),
    "g250":("sc","tin","peel","primary","retry","reopen","signs","joint"),
    "scalar":("scalar_base","review","pairs_only","pair"),
}


def metrics(p,i,r):
    labels = r["action"]
    x = c.score(p,i,labels)
    vals = dict(miss=x["miss"]/max(1,p.k),copies=x["copies"]/max(1,p.k),false=x["false"]/max(1,len(labels)),
                length=len(labels),combined=x["combined"],nonempty=float(bool(labels)),severe=float(p.k>0 and 2*x["miss"]>=p.k),
                over=float(len(labels)>p.k))
    for key in ("seconds","calls","spent","opening","exhausted","veto","trigger","selected","detected","kept","eligible","passes"):
        if r.get(key) is not None:
            vals[key] = float(r[key])
    if "raw" in r:
        vals["activity_mae"] = abs(r["raw"]-p.k)
    if "noise" in r or "noise_ratio" in r:
        vals["noise_mae"] = abs(r.get("noise",r.get("noise_ratio"))-1)
    if p.name=="steps8" and r["arm"] in ("new","narrow","strict","strict_wide","flat","finite"):
        # Identical placement quantiles even with equal energy or two levels.
        truth = t.s.words(p.seeds(i)[0],p.k,p.key[0])
        returned = set(labels)
        for tag,cut in (("weak",lambda j:j<10924),("strong",lambda j:j>=21846)):
            group = [w for w in truth if cut(w>>85)]
            if group:
                vals[tag] = sum(w not in returned for w in group)/len(group)
    return vals


def compare(p,arms):
    lead = "pair" if p.name.startswith("s") and "pair" in arms else next(
        (a for a in ("joint","shared","split","new","rule") if a in arms),None)
    pairs = {(a,lead) for a in arms if lead and a!=lead}
    stages = LADDERS.get(p.name,LADDERS["scalar"] if lead=="pair" else ())
    pairs.update(zip(stages,stages[1:]))
    if "finite" in arms:
        pairs.update((a,"finite") for a in ("new","limited","original","pilot","li","split","even","fixed") if a in arms)
    if "limited" in arms:
        pairs.update((a,"limited") for a in ("pilot","fixed","limited_old") if a in arms)
    if "strict" in arms:
        pairs.update((a,"strict") for a in ("pilot","narrow","finite","li","strict_wide") if a in arms)
    if "strict_wide" in arms:
        pairs.update([("new","strict_wide"),("narrow","strict"),("strict_wide","strict"),("strict","flat"),("narrow","flat")])
    if "limited_old" in arms:
        pairs.add(("fixed","limited_old"))
    if "lp" in arms and "finite" in arms:
        pairs.add(("lp","finite"))
    return sorted((a,b) for a,b in pairs if a in arms and b in arms and a!=b)


def estimate(p,frames,draws=2000):
    banks = [p.seeds(i)[1] for i in range(p.frames)]
    unique,idx = np.unique(banks,return_inverse=True)
    if len(frames)!=p.frames or len(set(Counter(banks).values()))!=1:
        raise ValueError("Unequal or incomplete paired installations")
    rng = np.random.default_rng([570920,p.first])
    w = rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=draws)
    weights = np.vstack([np.ones(p.frames),w[:,idx]])/p.frames
    by = defaultdict(dict)
    for i,rows in enumerate(frames):
        for r in rows:
            point = by[r["arm"],r["db"]]
            if i in point:
                raise ValueError("Duplicate measurement")
            point[i] = metrics(p,i,r)
    base = dict(panel=p.name,bits=p.key[0],uses=p.key[1],m=p.key[2],k=p.k,
                channel="GMAC" if p.name.startswith("g") else "Rayleigh",frames=p.frames,banks=len(unique))
    nodes,thresholds,pairs = [],[],[]
    samples = defaultdict(dict)
    for (arm,db),rows in sorted(by.items()):
        if len(rows)!=p.frames:
            raise ValueError("Unpaired energy grid")
        keys = sorted(set.intersection(*(set(r) for r in rows.values())))
        stats = {key:np.array([rows[i][key] for i in range(p.frames)]) for key in keys}
        nodes.append(dict(base,arm=arm,db=db,**{key:x.mean() for key,x in stats.items() if p.k or key not in
                          ("miss","copies","severe","combined")}))
        samples[arm][db] = stats
    for test,(fields,limits) in targets(p).items():
        curves = {}
        for arm,block in samples.items():
            levels = sorted(block)
            data = np.stack([[block[db][key] for key in fields] for db in levels])
            means = (weights@data.reshape(-1,p.frames).T).reshape(draws+1,len(levels),len(fields))
            lo,mid,hi = summary.crossing(levels,means,limits)
            left,right = summary.endpoint((lo,mid,hi),0),summary.endpoint((lo,mid,hi),2)
            curves[arm] = left,mid,right
            passed = (means[0]<=np.array(limits)+1e-14).all(1)
            status = ("bracketed" if np.isfinite(mid[0]) else "below" if passed.all() else
                      "reversal" if passed.any() else "unreached")
            lower,upper = summary.interval(left,right)
            thresholds.append(dict(base,arm=arm,test=test,db=mid[0],status=status,left=lo[0],right=hi[0],low=lower,high=upper,
                                   bracketed=np.isfinite(mid[1:]).mean(),reversals=int((np.diff(passed.astype(int))<0).sum())))
        for a,b in compare(p,samples):
            la,ma,ha = curves[a]
            lb,mb,hb = curves[b]
            # Only finite point estimates yield numerical savings. Keep open bootstrap endpoints open.
            low,high = summary.interval(la-hb,ha-lb)
            pairs.append(dict(base,test=test,control=a,candidate=b,saving=ma[0]-mb[0],low=low,high=high,
                              bracketed=np.isfinite(ma[1:]-mb[1:]).mean()))
    return nodes,thresholds,pairs


def write(path,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:v if not isinstance(v,float) or np.isfinite(v) else "" for k,v in row.items()})


def merge(dest,jobs,code,audit=False):
    panels = [p for p,ids in jobs if ids[0]==0]
    cached = archive(panels)
    nodes,thresholds,pairs = [],[],[]
    for name in dict.fromkeys(p.name for p in panels):
        group = [p for p in panels if p.name==name]
        p = group[0]
        if audit and not p.archive:
            continue
        frames = []
        for i in range(p.frames):
            rows = list(cached.get((name,i),[]))
            if not audit:
                for q in group:
                    rows.extend(c.read(dest,q,i,code))
            frames.append(rows)
        x,y,z = estimate(p,frames,draws=100 if audit else 2000)
        nodes.extend(x)
        thresholds.extend(y)
        pairs.extend(z)
    if audit:
        print("Prior 320-user 10% crossings", {r["arm"]:round(float(r["db"]),3) for r in thresholds
                                             if r["panel"]=="m8k320" and r["test"]=="sum10"})
        return
    folder = dest/"analysis"
    folder.mkdir(parents=True,exist_ok=True)
    for name,rows in (("nodes",nodes),("thresholds",thresholds),("paired",pairs)):
        write(folder/(name+".csv"),rows)
    import plots57
    plots57.draw(folder,nodes,thresholds,pairs)
    print(folder,Counter(r["status"] for r in thresholds))
