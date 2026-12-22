"""057. All receivers see the public design and a single cold observation."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/dec57_design"
sys.path.insert(0,str(ROOT/"jobs/056_feedback"))
import trials as prev
import predict as g
import study55 as prior
from trials import s, job

SERVICES = {"four":(100,3200,4), "long":(128,3200,8), "anchor":prior.ANCHOR, "single":prior.SINGLE,
            "six":(100,3200,6), "short":(100,3000,8),"extra4":(100,3600,4),"extra6":(100,3072,6)}
TRANSFER = {"six":(1.25,.5,.65),"short":(1.,7/16,.70),"extra4":(1.75,.5,.525),"extra6":(1.5,.5,.60)}


def panels():
    # name, seed, installations, draws per installation, service, load, paired grids
    for name,seed,grid in [("four",57000000,(2.5,4.,8.)),("long",57001000,(-3.25,-2.5,-1.5))]:
        arms = ["fixed","rule"] if name=="four" else ["fixed","rule","length","power"]
        yield name,seed,6,1,name,320,{a:grid for a in arms}

    yield "repeat",6011001,24,1,"single",300,{"review":(10.,16.,18.,21.)}
    for k,n,grid in [(100,8,(9.,10.,15.,16.,17.)),(200,12,(9.,10.,16.,17.,18.,19.,20.)),
                     (300,16,(9.,9.5,10.,16.,17.,18.,19.,20.,21.))]:
        yield f"scalar{k}",57004000+k*10,n,3,"single",k,{"review":grid}
    yield "edge100",57005000,8,3,"single",100,{"review":(8.5,18.,19.,20.)}
    yield "edge200",57006000,12,3,"single",200,{"review":(8.5,)}
    yield "repeatcheck",57300000,32,3,"single",300,{"review":(9.5,16.,17.,18.,20.)}
    # The original receiver still missed the 2% target in some resamples at the top of the grid.
    yield "edge300",57007000,16,3,"single",300,{"rule":(23.,)}
    yield "edgecheck",57300000,32,3,"single",300,{"rule":(23.,)}
    for name,seed,k,grid in [("four",57000000,320,(2.5,4.)),("long",57001000,320,(-3.25,-2.5))]:
        yield name+"split",seed,6,1,name,k,{a:grid for a in ("pair","wide","skew")}
    for name,seed,k,grid in [("four",57002000,200,(0.,2.5)),("long",57003000,200,(-5.,-3.5))]:
        yield name+"light",seed,6,1,name,k,{a:grid for a in ("fixed","rule","pair","wide","skew")}
    for name,seed,high,low in [("four",57000000,(2.5,4.),(0.,2.5)),("long",57001000,(-3.25,-2.5),(-5.,-3.5))]:
        yield name+"peak",seed,6,1,name,320,{"guard":high,"guard256":high}
        yield name+"weak",seed+2000,6,1,name,200,{"guard":low,"guard256":low}
    for name,seed,grid in [("four",57000000,(2.1,2.5,3.5)),("long",57001000,(-3.5,-3.25,-2.75))]:
        arms = ("rule","wide","pair","even") if name=="four" else ("rule","power","wide","even")
        yield name+"feedback",seed,6,1,name,320,{"new_"+a:grid for a in arms}
    for j,(name,k,grid,alt) in enumerate([
        ("four",320,(1.5,2.,2.5,3.,3.5,4.,5.),()),
        ("long",320,(-3.9,-3.55,-3.25,-3.,-2.7,-2.4,-2.),()),
        ("four",200,(.1,.7,1.3,1.9,2.6,3.2,4.),(-1.9,-1.4,-.9,-.2,.5,1.1,1.8)),
        ("long",200,(-5.6,-5.15,-4.75,-4.25,-3.75,-3.25,-2.75),(-6.35,-5.9,-5.45,-4.85,-4.35,-3.85,-3.35)),
        ("four",100,(-.3,.3,.9,1.6,2.3,2.9,3.7),(-2.5,-1.9,-1.3,-.7,.1,.8,1.6)),
        ("long",100,(-5.85,-5.4,-5.,-4.5,-4.,-3.5,-3.),(-6.6,-6.15,-5.7,-5.1,-4.6,-4.1,-3.6)),
    ]):
        choice = "wide" if name=="four" else "even"
        arms = {"rule":grid,choice:grid}
        if k==320:
            arms.update(new_rule=grid,**{"new_"+choice:grid})
        else:
            arms.update(fixed=alt if name=="four" else grid,limited=alt)
        yield f"{name}{k}",57100000+j*1000,8 if k==320 else 6,2,name,k,arms
    for name,seed,grid in [("six",57200000,(-2.7,-2.3,-2.,-1.7,-1.3,-1.,-.6,0.)),
                           ("short",57201000,(-4.9,-4.55,-4.3,-4.05,-3.8,-3.5,-3.15,-2.8))]:
        yield name+"320",seed,6,2,name,320,{"rule":grid,"change":grid}
    grid = (1.5,2.,2.5,3.,3.5,4.,5.)
    yield "nostress",57100000,8,2,"four",320,{"even":grid,"new_even":grid}
    grid = (.4,.9,1.4,2.,2.6,3.2,4.)
    yield "four250",57400000,6,2,"four",250,dict(rule=grid,wide=grid,fixed=(-1.,0.,.8,1.6,2.4,3.5,5.))
    for name,seed,n,arm,grid in [
        ("four",57500000,12,"wide",(1.8,2.2,2.6,3.,3.4,3.8,4.2)),
        ("six",57501000,12,"change",(-1.4,-1.,-.6)),
        ("long",57502000,8,"even",(-3.6,-3.25,-2.95,-2.65,-2.3)),
    ]:
        yield name+"check",seed,n,3,name,320,{"rule":grid,arm:grid}
        if name=="four":
            yield "evencheck",seed,n,3,name,320,{"even":grid}
    for name,seed,grid in [("extra4",57600000,(0.,.6,1.2,1.8,2.4,3.,3.6)),
                           ("extra6",57601000,(-2.6,-2.2,-1.8,-1.4,-1.,-.6,-.2,.2))]:
        yield name,seed,6,2,name,320,{"rule":grid,"change":grid}
    grid = (.8,1.25,1.7,2.15)
    yield "extra4check",57700000,8,3,"extra4",320,{"rule":grid,"change":grid}
    grid = (-1.9,-1.4)
    yield "longedge",57502000,8,3,"long",320,{"rule":grid,"even":grid}
    yield "stressedge",57500000,12,3,"four",320,{"even":(5.,6.5)}
    for j,k in enumerate((0,1,64,75)):
        yield f"boundary{k}",57900000+1000*j,8,4,"single",k,{"combined":(9.5,18.)}
    yield "onecheck",57904000,32,8,"single",1,{"combined":(9.5,18.)}


def design(service,arm):
    arm = arm.removeprefix("new_")
    key = SERVICES[service]
    if service in TRANSFER and arm in ("rule","change"):
        import risk
        spread,a,u = TRANSFER[service]
        base = replace(prior.design(key,"fixed"),spread=spread,quiet=round(key[1]*1024/30000))
        if arm=="rule":
            return base
        return risk.install(base,(a,1-a),(u,(1-a*u)/(1-a)))
    if arm in ("fixed","rule"):
        return prior.design(key,arm)
    base = prior.design(key,"rule")
    if arm in ("review","combined"):
        return base
    if arm=="limited":
        import risk
        return risk.install(base,(3/16,13/16),(.675,1.075)) if service=="four" else replace(base,spread=0.)
    if arm=="length":
        return replace(base,spread=.75)
    if arm=="power":
        return replace(prior.design(key,"fixed"),spread=base.spread)
    if arm=="even":
        import risk
        u = .475 if service=="four" else .65
        return risk.install(base,(.5,.5),(u,2-u))
    if arm in ("guard","guard256"):
        import risk
        h = 256 if arm=="guard256" else 512
        low = .5 if service=="four" else .675
        return risk.install(replace(base,length=h,cutoff=g.gate(key[2],h)),(9/16,7/16),(low,(16-9*low)/7))
    if arm in ("pair","wide","skew"):
        import risk
        fraction,low = {"four":{"pair":(.5,.50),"wide":(.5,.45),"skew":(.60,.5)},
                        "long":{"pair":(.6,.75),"wide":(.6,.70),"skew":(.7,.78)}}[service][arm]
        return risk.install(base,[fraction,1-fraction],[low,(1-low*fraction)/(1-fraction)])
    raise ValueError(arm)


def run(scenario,*,receiver):
    if receiver in ("review","combined"):
        import repeat57
        return repeat57.run(scenario,pairs=receiver=="combined",resume=receiver=="combined")
    if receiver=="054":
        return s.run(scenario,**(job.receiver("final") if scenario.design.service.m>1 else {}))
    if receiver=="056":
        return prev.decode(scenario,"new")
    raise ValueError(receiver)


def method(arm):
    if arm.startswith("new_"):
        return "056"
    return arm if arm in ("review","combined") else "054"


def tasks(name):
    # Condition on two selected failures. Swap only the public installation, then only the traffic and channel draws.
    if name in ("samebank","swap1","swap2","swap3","swap4"):
        grid = {"wide":(4.2,),"even":(4.2,)}
        if name=="samebank":
            return [(57800000+i,57500506,"four",320,grid) for i in range(12)]
        return [(seed,57800500+int(name[-1]),"four",320,grid) for seed in (57500018,57500019)]
    (_,seed,n,reps,service,k,grid), = [p for p in panels() if p[0]==name]
    return [(seed+i,seed+(2000 if name=="repeat" else 500)+i//reps,service,k,grid) for i in range(n*reps)]


def trial(task,verbose=False):
    seed,public,service,k,grid = task
    rows = []
    book = None
    if any(method(arm)=="056" for arm in grid):
        import soft
        soft.build()
    for arm,levels in grid.items():
        plan = design(service,arm)
        geometry = (plan.length,plan.quiet,plan.j)
        if book is None or key!=geometry:
            book = None
            book = s.geometry(plan,public)
            key = geometry
        bank = replace(book,energy=s.energy(plan),r=plan.r)
        for db in levels:
            frame,truth,v = s.transmit(plan,bank,seed,k,db)
            start = process_time()
            action,meta = run(frame,receiver=method(arm))
            duration = process_time()-start
            row = dict(arm=arm,receiver=method(arm),service=service,k=k,seed=seed,public=public,db=db,plan=asdict(plan),
                       action=list(action),seconds=duration,first=meta["rounds"][0][1],noise_ratio=meta["vhat"]/v,
                       **prev.score(truth,list(action)),**meta)
            rows.append(row)
            if verbose:
                print(seed,service,k,arm,db,row["miss"],row["false"],round(duration,2),flush=True)
    return rows


def validate(task,rows):
    seed,public,service,k,grid = task
    if sorted((r["arm"],r["db"]) for r in rows)!=sorted((a,d) for a,ds in grid.items() for d in ds):
        raise ValueError("Different or incomplete energy grid")
    bits = SERVICES[service][0]
    truth = s.words(seed,k,bits)
    for r in rows:
        arm = r["arm"]
        if (r["seed"],r["public"],r["service"],r["k"],r["receiver"])!=(seed,public,service,k,method(arm)):
            raise ValueError("Different experiment")
        if r["plan"]!=json.loads(json.dumps(asdict(design(service,arm)))):
            raise ValueError("Different transmitter")
        action = r["action"]
        if not len(set(action))==len(action)<=320 or any(type(w)!=int or not 0<=w<2**bits for w in action):
            raise ValueError("Invalid output")
        if any(r[a]!=v for a,v in prev.score(truth,action).items()) or not 0<r["seconds"]<np.inf:
            raise ValueError("Invalid measurement")
        if not 0<=r["spent"]<=r["plan"]["allowance"] or not 0<r["noise_ratio"]<np.inf:
            raise ValueError("Invalid check budget or noise estimate")
    return rows


def read(name):
    return [r for task in tasks(name) for r in validate(task,json.loads((OUT/name/f"{task[0]}.json").read_text()))]


def save(item):
    name,task = item
    path = OUT/name/f"{task[0]}.json"
    if not path.exists():
        rows = trial(task,True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows,allow_nan=False,default=lambda x:x.item()))
        validate(task,json.loads(tmp.read_text()))
        tmp.replace(path)
    return validate(task,json.loads(path.read_text()))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("names",nargs="+")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--read",action="store_true")
    args = parser.parse_args()
    if args.read:
        for name in args.names:
            prev.report(read(name))
    else:
        with ProcessPoolExecutor(args.workers,initializer=job.compare.build_worker) as pool:
            for name in args.names:
                (OUT/name).mkdir(parents=True,exist_ok=True)
                prev.report([r for rows in pool.map(save,[(name,t) for t in tasks(name)]) for r in rows])
