"""Paired complete-frame designs with locked public settings. Re-score the full actions on every read."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from time import perf_counter

import numpy as np

import compare
import predict as g
import service54 as d
from predict import Service, standard, gate

OUT = g.OUT/"frames"


def probe(name):
    if name=="checks":
        a = standard(Service(100,3200,8))
        designs = dict(half=a,j14=replace(a,j=14),j16=replace(a,j=16),t16=replace(a,r=16,allowance=640),
                       t17=replace(a,r=17,allowance=1280),t19=replace(a,r=19,allowance=5120),w16=replace(a,width=16),
                       w64=replace(a,width=64))
        return 5600000,6,[(100,-5.5),(250,-4.9),(320,-3.4)],designs
    if name.startswith("length"):
        b,m,n = map(int,name[6:].split("_"))
        a = standard(Service(b,n,m))
        cases = {(100,8,3200):[(100,-5.45),(250,-4.8),(320,-3.3)],(64,8,3200):[(100,-5.),(250,-4.5),(320,-4.)],
                 (128,8,3200):[(100,-5.),(200,-4.),(250,-3.)],(100,4,3200):[(100,-1.4),(200,1.),(250,6.)],
                 (100,16,3200):[(100,-8.),(250,-8.),(320,-8.)],(100,8,30000):[(250,-5.5,)],
                 (160,16,3200):[(100,-7.),(250,-6.5),(320,-6.)],(100,1,30000):[(250,10.),(250,13.5)]}
        designs = {f"c{h}":replace(a,length=h,cutoff=gate(m,h)) for h in (128,256,512) if h>=b+3}
        return 5600100+100*list(cases).index((b,m,n)),6,cases[b,m,n],designs
    if name=="power":
        a = standard(Service(100,3200,8))
        designs = {f"power{v}":replace(a,spread=v/100) for v in (0,50,75,100,125)}
        return 5601000,8,[(100,-5.5),(250,-4.8),(300,-3.9),(320,-3.5)],designs
    raise KeyError(name)


# Frozen before running any of the 561+ panels. Last two fields reproduce the design-time choice.
SERVICES = {
    "anchor":(100,3200,8,.10,256,.75),
    "short":(64,3200,8,.10,128,0.),
    "four":(100,3200,4,.10,256,2.),
    "sixteen":(100,3200,16,.10,256,0.),
    "large":(100,3200,50,.05,256,0.),
    "long":(128,3200,8,.10,512,1.25),
    "single":(100,30000,1,.10,512,0.),
    "dense":(100,3000,8,.10,256,1.),
    "six":(80,4608,6,.10,256,0.),
    "twelve":(128,6000,12,.10,256,0.),
    "extended":(160,4800,16,.10,512,0.),
    "room":(100,6400,4,.10,256,0.),
    "strict":(96,4096,10,.05,256,0.),
}


def locked(name):
    b,n,m,target,h,spread = SERVICES[name]
    return next(a for a in g.candidates(Service(b,n,m,target)) if (a.length,a.spread)==(h,spread))


# Every active arm on a node shares the same observations' underlying sources and disturbances.
PANELS = {
    "anchor":(5610000,16,{100:(-5.95,-5.6,-5.3,-5.,-4.65),250:(-5.3,-5.,-4.7,-4.4,-4.),320:(-3.9,-3.5,-3.1,-2.7,-2.2,-1.6)}),
    "short":(5610100,12,{80:(-5.9,-5.45,-5.,-4.55,-4.),310:(-5.5,-5.,-4.5,-4.,-3.5,-3.)}),
    "four":(5610200,12,{100:(-2.,-1.5,-.5,.5,1.,1.75),250:(1.,2.,3.,5.,7.),320:(4.,6.,9.,13.)}),
    "sixteen":(5610300,10,{100:(-9.,-8.6,-8.2,-7.8),320:(-8.6,-8.2,-7.8,-7.4,-7.)}),
    "large":(5610400,8,{200:(-13.,-12.7,-12.4,-12.1,-11.7,-11.2,-10.7)}),
    "long":(5610500,10,{100:(-6.,-5.5,-5.,-4.5,-4.),310:(-3.,-2.,-1.,0.,2.,5.)}),
    "single":(5610600,10,{250:(8.5,9.5,10.5,11.5,13.5)}),
    "dense":(5610700,16,{80:(-5.9,-5.55,-5.2,-4.85,-4.5),240:(-5.3,-5.,-4.7,-4.4,-4.),310:(-4.,-3.6,-3.2,-2.8,-2.3,-1.6,-.8)}),
    "six":(5610800,12,{80:(-4.2,-3.8,-3.4,-3.,-2.6),310:(-3.7,-3.3,-2.9,-2.5,-2.1,-1.6)}),
    "twelve":(5610900,10,{80:(-8.3,-7.9,-7.5,-7.1),310:(-7.9,-7.5,-7.1,-6.7,-6.3)}),
    "extended":(5611000,10,{80:(-9.6,-9.2,-8.8,-8.4,-8.),310:(-9.,-8.5,-8.,-7.5,-7.,-6.5)}),
    "room":(5611100,12,{80:(-2.4,-2.,-1.6,-1.2,-.8),310:(-1.9,-1.5,-1.1,-.7,-.3,.1)}),
    "strict":(5611200,12,{80:(-6.7,-6.3,-5.9,-5.5,-5.1),310:(-6.4,-6.,-5.6,-5.2,-4.8,-4.4)}),
}

MIX = {
    "anchor":((11905,.8),(5972,.9),(14891,1.2)),
    "dense":((19342,.8),(1596,1.2),(11830,1.3)),
    "long":((17122,.7),(1870,.8),(13776,1.4)),
    "four":((11318,.5),(7050,.6),(1613,1.5),(12787,1.6)),
}

PANELS_BY_STUDY = {
    "development":"checks power length100_8_3200 length64_8_3200 length128_8_3200 length100_16_3200 "
                  "length100_4_3200 length100_8_30000 length160_16_3200 length100_1_30000",
    "assessment":" ".join(PANELS),
    "followup":"mix_anchor mix_dense mix_four mix_long passes_anchor passes_dense passes_four passes_long "
               "fine factor installed shift final_anchor final_dense norms correlation bridge",
    "direction":"axis_anchor axis_dense axis_four axis_sixteen axis_large verify_anchor verify_dense verify_four direction",
    "ranking":"rank_8 rank_16 rank_24 rank_32 rank_20 rank_50",
    "array":"receiver_sixteen receiver_anchor receiver_dense receiver_four receiver_short receiver_room receiver_strict "
            "receiver_long receiver_six receiver_twelve receiver_extended",
    "alternative":"reselect_dense reselect_four reselect_twelve reselect_room",
    "deployed":"release unseen unseen_twelve unseen_length field fine_four sparse",
}


def stage(name):
    if name=="sparse":
        p = replace(locked("anchor"),passes=32,score="scatter",limit=1024)
        return 5742000,384,[(0,-4.),(1,-4.),(10,-4.)],dict(rule=p)
    if name=="field":
        p = replace(locked("anchor"),passes=32,score="scatter",limit=1024)
        cases = [(0,-4.),(1,-4.),(10,-4.),(80,-4.8),(240,-4.3),(310,-2.8),(320,-2.8)]
        cases += [(k,db,law) for law in ("fixed_norm","shadow","corr70") for k,db in ((250,-4.),(320,-2.5))]
        return 5740000,16,cases,dict(rule=p,robust=replace(p,spread=1.))
    if name=="fine_four":
        p = replace(locked("four"),passes=32)
        return 5741000,24,[(320,db) for db in (3.,4.,5.,6.,7.,8.,9.,10.,12.)],dict(rule=p,cov=replace(p,score="scatter"))
    if name in ("unseen","unseen_twelve","unseen_length"):
        specs = {
            "unseen":(5732000,112,3456,8,.75,{90:(-6.,-5.65,-5.3,-4.95,-4.6),
                      215:(-5.6,-5.25,-4.9,-4.55,-4.2),315:(-4.,-3.6,-3.2,-2.8,-2.3,-1.7,-1.)}),
            "unseen_twelve":(5733000,128,3200,12,.75,{90:(-8.,-7.6,-7.2,-6.8,-6.4),315:(-6.5,-6.,-5.5,-5.,-4.5,-4.,-3.)}),
            "unseen_length":(5734000,100,30000,8,0.,{310:(-6.6,-6.3,-6.,-5.7,-5.4,-5.1)})}
        base,b,n,m,s,grid = specs[name]
        p = Service(b,n,m)
        a = standard(p,spread=s,passes=32,score="scatter",limit=1024,cutoff=gate(m,256))
        return base,12,[(k,db) for k,v in grid.items() for db in v],dict(rule=a,equal=standard(p,"equal"),half=standard(p))
    if name=="release":
        p = replace(locked("anchor"),passes=32,score="scatter",limit=1024)
        grid = {100:(-6.,-5.75,-5.5,-5.25,-5.),250:(-5.4,-5.15,-4.9,-4.65,-4.4),
                300:(-4.8,-4.5,-4.2,-3.9,-3.6,-3.3),320:(-4.35,-4.1,-3.85,-3.6,-3.3,-3.,-2.6)}
        designs = dict(rule=p,half=standard(p.service),mix=replace(p,mix=MIX["anchor"],spread=0.))
        return 5710000,24,[(k,db) for k,v in grid.items() for db in v],designs
    if name.startswith("reselect_"):
        key = name[9:]
        p = replace(locked(key),passes=32,score="scatter",limit=1024)
        candidate = replace(p,spread=.75) if key=="dense" else replace(p,length=512,cutoff=gate(p.service.m,512))
        grid = {"dense":{80:(-5.9,-5.6,-5.3,-5.,-4.7),240:(-5.1,-4.8,-4.5,-4.2),310:(-4.1,-3.8,-3.5,-3.2,-2.9)},
                "room":{310:(-2.4,-2.1,-1.8,-1.5,-1.2,-.9)},
                "twelve":{310:(-8.5,-8.2,-7.9,-7.6,-7.3,-7.)},
                "four":{100:(0.,.5,1.,1.5),250:(.5,1.,1.5,2.,2.5,3.),320:(3.,5.,7.,9.,11.,13.)}}
        return PANELS[key][0]+110000,12,[(k,db) for k,v in grid[key].items() for db in v],dict(rule=p,candidate=candidate)
    if name=="direction":
        p = replace(locked("sixteen"),passes=32,score="scatter",limit=1024)
        cases = [(100,db) for db in (-9.3,-9.1,-8.9,-8.7,-8.5)]+[(320,db) for db in (-8.9,-8.7,-8.5,-8.3,-8.1)]
        return 5700000,20,cases,dict(rule=p,innovation=replace(p,soft="innovation"))
    if name.startswith("receiver_"):
        key = name[9:]
        p = replace(locked(key),passes=32)
        cov = replace(p,score="scatter",limit=1024)
        grid = {
            "anchor":{100:(-5.9,-5.6,-5.3,-5.),250:(-5.3,-5.,-4.7,-4.4),320:(-4.2,-3.9,-3.6,-3.3,-3.)},
            "dense":{240:(-4.9,-4.6,-4.3,-4.),310:(-4.,-3.7,-3.4,-3.1,-2.8)},
            "four":{250:(.5,1.,1.5,2.,2.5,3.5),320:(5.,7.,9.,11.,13.)},
            "sixteen":{100:(-9.3,-9.,-8.7,-8.4,-8.1),320:(-8.9,-8.6,-8.3,-8.,-7.7,-7.4)},
            "strict":{310:(-6.6,-6.3,-6.,-5.7,-5.4,-5.1)},
            "six":{310:(-4.1,-3.8,-3.5,-3.2,-2.9,-2.6)},
            "extended":{310:(-9.5,-9.2,-8.9,-8.6,-8.3,-8.)},
            "twelve":{310:(-8.3,-8.,-7.7,-7.4,-7.1)},
            "short":{310:(-5.6,-5.3,-5.,-4.7,-4.4)},
            "room":{310:(-2.2,-1.9,-1.6,-1.3,-1.,-.7)},
            "long":{310:(-4.,-3.5,-3.,-2.5,-2.,-1.5,-1.)}}
        count = 16 if key in ("anchor","dense") else 10
        designs = dict(rule=p,cov=cov,both=replace(cov,soft="innovation"))
        return PANELS[key][0]+80000,count,[(k,db) for k,v in grid[key].items() for db in v],designs
    if name in ("norms","correlation"):
        a = replace(locked("anchor"),passes=32)
        if name=="norms":
            cases = [(k,db,law) for law in ("fixed_norm","shadow","rayleigh")
                     for k,db in ((100,-4.5),(250,-4.),(320,-3.),(320,-2.5),(320,-1.5))]
            return 5680000,12,cases,dict(rule=a,robust=replace(a,spread=1.))
        cases = [(250,db,"corr70") for db in (-4.,-3.,-2.,-1.,0.)]
        return 5680100,12,cases,dict(rule=a,robust=replace(a,spread=1.),wide=replace(a,spread=1.5))
    if name.startswith("verify_"):
        key = name[7:]
        p = replace(locked(key),passes=32)
        grid = {
            "anchor":{100:(-5.6,-5.3,-5.),250:(-5.,-4.7,-4.4),320:(-4.,-3.8,-3.6,-3.4,-3.2,-2.9)},
            "dense":{240:(-4.8,-4.5,-4.2,-3.9),310:(-3.8,-3.55,-3.3,-3.05,-2.8)},
            "four":{250:(1.,1.5,2.,2.5,3.),320:(5.,7.,9.,11.,13.)}}
        count = 24 if key=="anchor" else 16
        return PANELS[key][0]+60000,count,[(k,db) for k,v in grid[key].items() for db in v],dict(
            rule=p,innovation=replace(p,soft="innovation"))
    if name.startswith("rank_"):
        m = int(name[5:])
        s = Service(100,3200,m,.10 if m<=16 else .05)
        a = standard(s,"equal",cutoff=gate(m,256))
        energy = {8:(-5.3,-2.8),16:(-8.4,-8.),20:(-9.,-8.6),24:(-9.5,-9.2),32:(-10.5,-10.2),50:(-12.4,-11.8)}
        arms = dict(rule=a,cov=replace(a,score="scatter",limit=1024))
        if m<=16:
            arms["wide"] = replace(a,score="scatter")
        return 5650000+100*m,8,list(zip((200,310),energy[m])),arms
    if name.startswith("final_"):
        key = name[6:]
        p = locked(key)
        a = replace(p,passes=32)
        designs = dict(rule=a,equal=standard(p.service,"equal"),half=standard(p.service))
        if key in ("anchor","dense"):
            designs["mix"] = replace(a,mix=MIX[key],spread=0.)
        grid = {
            "anchor":{80:(-6.,-5.65,-5.3,-4.95),240:(-5.35,-5.05,-4.75,-4.45),320:(-4.,-3.65,-3.3,-2.95,-2.6,-2.)},
            "dense":{80:(-5.95,-5.6,-5.25,-4.9,-4.55),240:(-5.2,-4.9,-4.6,-4.3,-4.),310:(-3.8,-3.4,-3.,-2.5,-2.,-1.5)},
        }
        return PANELS[key][0]+50000,18,[(k,db) for k,v in grid[key].items() for db in v],designs
    if name=="bridge":
        s = Service(100,30000,8)
        p = standard(s,"equal",cutoff=gate(8,256))
        return 5664000,12,[(k,db) for k in (80,310) for db in (-6.4,-6.05,-5.7,-5.35,-5.)],dict(
            rule=p,half=standard(s),short=replace(p,length=128,cutoff=gate(8,128)),long=replace(p,length=512,cutoff=gate(8,512)))
    if name.startswith("axis_"):
        key = name[5:]
        p = locked(key)
        cases = {"anchor":[(100,-5.3),(250,-4.7),(320,-3.5)],"four":[(250,2.),(320,9.)],
                 "sixteen":[(100,-8.6),(320,-8.2)],"large":[(200,-12.4)],"dense":[(240,-4.4),(310,-3.2)]}
        return PANELS[key][0]+30000,6,cases[key],dict(rule=p,scale=replace(p,soft="scale"),
                                                     innovation=replace(p,soft="innovation"))
    if name=="factor":
        p = locked("long")
        low = replace(p,length=256,cutoff=gate(p.service.m,256))
        return 5624000,12,[(100,-5.),(310,-2.),(310,0.),(310,2.)],dict(
            rule=p,short=low,half=replace(low,spread=.5),longhalf=replace(p,spread=.5))
    if name.startswith("passes_"):
        key = name[7:]
        p = locked(key)
        cases = {"anchor":[(100,-5.3),(250,-4.7),(320,-3.9),(320,-3.5),(320,-3.1),(320,-2.7)],
                 "dense":[(240,-4.4),(310,-3.6),(310,-3.2),(310,-2.8)],
                 "four":[(250,1.),(250,2.),(250,3.),(320,6.),(320,9.),(320,13.)],
                 "long":[(310,-3.),(310,-2.5),(310,-2.),(310,-1.5)]}
        return PANELS[key][0]+20000,16,cases[key],dict(rule=p,extra=replace(p,passes=32))
    if name.startswith("mix_"):
        key = name[4:]
        p = locked(key)
        base,_,grid = PANELS[key]
        return base+10000,12,[(k,db) for k,v in grid.items() for db in v],dict(rule=p,mix=replace(p,spread=0.,mix=MIX[key]))
    if name=="fine":
        _,_,_,designs = stage("single")
        return 5622000,24,[(250,db) for db in (9.,9.3,9.6,9.9,10.2,10.5,10.8)],designs
    if name in ("installed","shift"):
        p = locked("anchor")
        if name=="installed":
            cases = [(0,-4.),(1,-4.),(10,-4.),(80,-4.8),(240,-4.3),(310,-2.8),(320,-2.8)]
            return 5623000,20,cases,dict(rule=p,half=standard(p.service))
        cases = [(k,db,law) for law in ("shadow","corr70","fixed_norm") for k,db in ((100,-4.5),(250,-4.),(320,-2.5))]
        return 5623100,12,cases,dict(rule=p,half=standard(p.service))
    if name not in PANELS:
        return probe(name)
    base,count,grid = PANELS[name]
    a = locked(name)
    designs = dict(rule=a,equal=standard(a.service,"equal"),half=standard(a.service))
    if name=="large":
        designs.pop("half")
    return base,count,[(k,db) for k,values in grid.items() for db in values],designs


def identity(plan):
    params = asdict(plan)
    if not plan.mix:
        params.pop("mix")
    if plan.soft=="raw":
        params.pop("soft")
    return hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:16]


def measure(plan,bank,seed,public,k,db,law,arm,setup):
    obs,truth,var = d.transmit(plan,bank,seed,k,db,law)
    start = perf_counter()
    result,meta = d.run(obs)
    elapsed = perf_counter()-start
    miss,false,returned = (Counter(truth)-result).total(),(result-Counter(truth)).total(),result.total()
    first = list(result)[:meta["rounds"][0][1]]
    return dict(seed=seed,bank=public,arm=arm,plan=identity(plan),k=k,db=db,law=law,action=sorted(result.elements()),
                miss=miss,false=false,length=returned,membership=sum(x not in result for x in truth),
                first_ok=sum(x in truth for x in first),seconds=elapsed,setup=setup,
                noise_ratio=meta.pop("vhat")/var,sent=float(bank.energy[[x>>plan.payload for x in truth]].sum()),**meta)


def validate(rows,seed,public,points,plans):
    expected = Counter((k,db,law,a) for k,db,law,arms in points for a in arms)
    if Counter((r["k"],r["db"],r["law"],r["arm"]) for r in rows)!=expected or max(expected.values())!=1:
        raise ValueError("Missing, duplicate or unexpected rows")
    for r in rows:
        plan = plans[r["arm"]]
        if (r["seed"],r["bank"],r["plan"])!=(seed,public,identity(plan)):
            raise ValueError("Wrong design, seed or installation")
        k,b = r["k"],plan.payload
        got = Counter(r["action"])
        words = d.words(seed,k,plan.service.bits)
        truth = Counter(words)
        metrics = ((truth-got).total(),(got-truth).total(),got.total(),sum(x not in got for x in words))
        if metrics!=(r["miss"],r["false"],r["length"],r["membership"]):
            raise ValueError("Score mismatch")
        if any(type(w)!=int or not 0<=w<1<<plan.service.bits for w in got) or len({w>>b for w in got})!=got.total():
            raise ValueError("Invalid report or repeated placement")
        if abs(r["sent"]-d.energy(plan)[[w>>b for w in words]].sum())>1.e-8:
            raise ValueError("Wrong transmitted energy")
        rounds = r["rounds"]
        if not (1<=len(rounds)<=plan.passes and sum(n for n,_ in rounds)==r["calls"] and
                (0 if r["veto"] else sum(a for _,a in rounds))==got.total()<=g.CAP and
                0<=r["first_ok"]<=min(got.total(),rounds[0][1]) and all(0<=a<=n<=plan.limit for n,a in rounds)):
            raise ValueError("Invalid cancellation trace")
        if not (0<=r["tested"]<=r["calls"]*plan.width and 0<=r["spent"]<=plan.allowance+1.e-8 and
                0<r["noise_ratio"]<np.inf and 0<=r["estimate"]<=g.CAP and np.isfinite(r["raw"]) and
                0<r["seconds"]<np.inf and 0<r["setup"]<np.inf):
            raise ValueError("Invalid receiver metadata")
    return rows


def trial(task):
    path,seed,public,points,plans = task
    if path.exists():
        validate(json.loads(path.read_text()),seed,public,points,plans)
        return seed,0.
    by_geom = defaultdict(list)
    for k,db,law,arms in points:
        for a in arms:
            p = plans[a]
            by_geom[p.service,p.j,p.length,p.quiet].append((a,k,db,law))
    rng = np.random.default_rng([56000,seed])
    rows = []
    for group in by_geom.values():
        start = perf_counter()
        bank = d.geometry(plans[group[0][0]],public)
        setup = perf_counter()-start
        for i in rng.permutation(len(group)):
            a,k,db,law = group[i]
            p = plans[a]
            b = replace(bank,r=p.r,energy=d.energy(p))
            rows.append(measure(p,b,seed,public,k,db,law,a,setup))
        del b,bank
    validate(rows,seed,public,points,plans)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows,allow_nan=False,separators=(",",":")))
    tmp.replace(path)
    return seed,round(sum(r["seconds"] for r in rows),2)


def tasks(name):
    if name=="paper_match":
        import pbs
        plan = stage("release")[3]["rule"]
        result = []
        for seed,public,grid in pbs.schedule(5470001):
            k = grid[0][1]
            dbs = pbs.GRIDS[k][0]
            if k==300:
                dbs = (-4.8,-4.5,*dbs)
            points = [(k,db,"rayleigh",("rule",)) for db in dbs]
            result.append((OUT/name/f"{seed}.json",seed,public,points,{"rule":plan}))
        return result
    base,count,cases,plans = stage(name)
    points = []
    for k,db,*extra in cases:
        law = extra[0] if extra else "rayleigh"
        points.append((k,db,law,extra[1] if len(extra)>1 else tuple(plans)))
    def installation(s):
        if name=="sparse":
            return (5740000,5742000,5743000)[(s-base-1)//128]
        return base if name in ("installed","field") else s
    return [(OUT/name/f"{s}.json",s,installation(s),points,plans) for s in range(base+1,base+count+1)]


def read(name,partial=False):
    return [r for path,*task in tasks(name) if not partial or path.exists()
            for r in validate(json.loads(path.read_text()),*task)]


def show(name,partial=False):
    grouped = defaultdict(list)
    for r in read(name,partial):
        grouped[r["law"],r["k"],r["db"],r["arm"]].append(r)
    print(name,"law k db arm count miss% false% sum% severe exhausted first calls work seconds")
    for key,rs in sorted(grouped.items()):
        miss = np.mean([r["miss"]/max(1,r["k"]) for r in rs])
        false = np.mean([r["false"]/max(1,r["length"]) for r in rs])
        print(*key,len(rs),*np.round(100*np.array([miss,false,miss+false]),2),
              sum(r["k"]>0 and r["miss"]*2>=r["k"] for r in rs),sum(r["exhausted"] for r in rs),
              *np.round([np.mean([r[x] for r in rs]) for x in ("first_ok","calls","spent","seconds")],2))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("panels",nargs="*")
    ap.add_argument("--all",action="store_true",help="Run every study in the manifest")
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--show",action="store_true")
    options = ap.parse_args()
    if bool(options.panels)==options.all:
        ap.error("Specify panel names or --all")
    if options.all:
        options.panels = " ".join(PANELS_BY_STUDY.values()).split()
    if not options.show:
        todo = []
        for panel in options.panels:
            (OUT/panel).mkdir(parents=True,exist_ok=True)
            todo += tasks(panel)
        with ProcessPoolExecutor(options.workers,initializer=compare.build_worker) as pool:
            for seed,t in pool.map(trial,todo):
                print(seed,t,flush=True)
    for panel in options.panels:
        show(panel,options.show)
