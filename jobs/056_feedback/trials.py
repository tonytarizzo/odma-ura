"""Job 056 paired experiments. Only simulate() sees the source and channel parameters."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter,process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/dec56_feedback"
sys.path[:0] = [str(ROOT/"jobs"/name) for name in ("054_fading","055_comparisons")]
import final54 as job
import service54 as s

TRANSFER = {"m6":(100,3840,6,256),"m12":(100,2880,12,256),
            "b64":(64,3072,8,128),"b128":(128,4096,8,512)}


def panels():
    yield "narrow100",56220000,16,"anchor",100,(-6.3,-6.,-5.8,-5.6,-5.4),("cert19",)
    yield "narrow250",56210000,16,"anchor",250,(-5.65,-5.45,-5.25,-5.05,-4.85),("cert19",)
    yield "narrow320",56200000,32,"anchor",320,(-4.75,-4.6,-4.45,-4.3,-4.15,-4.),("cert19",)
    # At 300 users retain the first 24 draws and 40 additional draws to check a single influential stall.
    for i,(k,n,grid) in enumerate(((100,24,(-5.8,)),(250,24,(-5.3,)),(300,64,(-4.9,)),(320,32,(-4.6,-4.)))):
        yield f"split{k}",56430000+100*i,n,"anchor",k,grid,("flat18","split18")
    yield "repeat4",56420000,24,"four",320,(1.9,2.25,2.6,2.95,3.3),("final","new")
    yield "pilot16",6001001,18,"sixteen",100,(-9.85,-9.65,-9.45,-9.25,-9.05,-8.7),("new",)
    yield "bothlow",56220000,16,"anchor",100,(-6.3,-6.,-5.8,-5.6,-5.4),("lp19",)
    yield "bothmid",56210000,16,"anchor",250,(-5.65,-5.45,-5.25,-5.05,-4.85),("lp19",)
    yield "bothhigh",56200000,32,"anchor",320,(-4.75,-4.6,-4.45,-4.3,-4.15),("lp19",)
    yield "fast50",56270000,16,"large",300,(-13.5,-13.2,-12.9,-12.6,-12.3),("group2_ridge",)
    yield "lowend",56240000,16,"anchor",100,(-5.2,-4.9),("cert18","cert19")
    yield "midend",56350000,16,"anchor",250,(-4.7,),("cert19","lp19","new_equal","new_tight")
    yield "highend",56200000,32,"anchor",320,(-3.8,),("new_tight",)
    yield "banks",56410000,32,"anchor",320,(-4.3,-4.1,-3.9,-3.7),("new_tight","cert19","lp19")
    yield "bankcontrol",56410000,32,"anchor",320,(-3.9,-3.7,-3.5,-3.3),("final",)
    yield "timing",56400000,16,"large",300,(-12.9,),("final","new","ridge","group2","group2_ridge")
    yield "timing8",56440000,12,"anchor",320,(-4.6,-4.),("final","new","lp","lp19","cert19")
    yield "direct4",56250000,16,"four",320,(2.,2.5),("direct",)
    yield "direct8",56200000,32,"anchor",320,(-4.75,-4.6),("direct",)
    yield "lp19low",56240000,16,"anchor",100,(-4.9,-4.6,-4.3,-4.),("lp19",)
    yield "lp19mid",56350000,16,"anchor",250,(-4.4,-4.1,-3.8,-3.5),("lp19",)
    yield "lp19high",56230000,24,"anchor",320,(-4.2,-4.,-3.8,-3.6),("lp19",)
    yield "lp320",56200000,32,"anchor",320,(-4.75,-4.6,-4.45,-4.3,-4.15),("lp",)
    yield "lp250",56210000,16,"anchor",250,(-5.65,-5.45,-5.25,-5.05),("lp",)
    yield "lp100",56220000,16,"anchor",100,(-6.3,-6.,-5.8,-5.6,-5.4),("lp",)
    yield "certedge",56230000,24,"anchor",320,(-4.2,-4.1),("cert18","cert19")
    yield "certmid",56350000,16,"anchor",250,(-4.4,-4.1,-3.8,-3.5),("cert19",)
    yield "cert18mid",56350000,16,"anchor",250,(-4.7,-4.4,-4.1,-3.8,-3.5),("cert18",)
    yield "ridgecurve",56270000,16,"large",300,(-13.5,-12.6,-12.3),("ridge",)
    yield "groups50",56270000,16,"large",300,(-13.2,-12.9,-12.6),("group1","group2")
    yield "groups16",56260000,16,"sixteen",320,(-8.75,-8.6),("group1","group2")
    yield "pair100",56220000,16,"anchor",100,(-6.3,-6.,-5.8,-5.6,-5.4),("pair",)
    yield "pair250",56210000,16,"anchor",250,(-5.65,-5.45,-5.25,-5.05,-4.85),("pair",)
    yield "pair8",56200000,32,"anchor",320,(-4.9,-4.75,-4.6,-4.45,-4.3),("pair",)
    yield "control10",56220000,16,"anchor",100,(-5.2,-5.),("final","new")
    yield "cert320",56230000,24,"anchor",320,(-4.,-3.8,-3.6),("cert18","cert19")
    yield "cert100",56240000,16,"anchor",100,(-4.6,-4.3,-4.),("cert18","cert19")
    yield "ridge8",56200000,16,"anchor",320,(-4.75,-4.6),("ridge",)
    yield "ridge16",56260000,16,"sixteen",320,(-8.9,-8.75),("ridge",)
    yield "ridge50",56270000,16,"large",300,(-13.2,-12.9),("ridge",)
    yield "tight10",56200000,32,"anchor",320,(-4.75,-4.6,-4.45,-4.3,-4.15,-4.),("new_tight",)
    yield "tightlow",56220000,16,"anchor",100,(-6.3,-6.,-5.8,-5.6,-5.4),("new_tight",)
    yield "tight250",56210000,16,"anchor",250,(-5.65,-5.45,-5.25,-5.05,-4.85),("new_tight",)
    yield "control2",56230000,24,"anchor",320,(-3.2,),("final","new")
    yield "control100",56240000,16,"anchor",100,(-3.7,),("final","new","new_tight","new_equal")
    yield "ablate2",56230000,24,"anchor",320,(-4.,-3.8,-3.6),("narrow18","full20")
    yield "reliable250",56350000,16,"anchor",250,(-4.4,-4.1,-3.8,-3.5,-3.2),("final","new","new_tight","new_equal")
    yield "spending",56080000,16,"anchor",320,(-4.6,-3.5),("cache","profile","reduced")
    yield "spending20",56230000,16,"anchor",320,(-4.2,-4.),("reuse20","filter20")
    yield "six",56300000,12,"m6",300,(-4.,-3.7,-3.4,-3.),("final","new")
    yield "twelve",56310000,12,"m12",300,(-7.5,-7.2,-6.9,-6.6),("final","new")
    yield "short",56320000,12,"b64",300,(-5.35,-5.05,-4.75,-4.45),("final","new")
    yield "long",56330000,12,"b128",300,(-5.55,-5.3,-5.05,-4.8),("final","new")
    yield "old50",56270000,16,"large",300,(-12.9,-12.6,-12.3,-12.,-11.6),("final",)
    yield "new50",56270000,16,"large",300,(-13.5,-13.2,-12.9,-12.6,-12.3),("new",)
    yield "pilot50",56270000,16,"large",300,(-12.9,-12.6,-12.3,-12.,-11.6),("paper",)
    yield "reliable320",56230000,24,"anchor",320,(-4.2,-4.,-3.8,-3.6,-3.4),("final","new","new_equal","new_tight")
    yield "reliable100",56240000,16,"anchor",100,(-4.9,-4.6,-4.3,-4.),("final","new","new_equal","new_tight")
    yield "confirm4",56250000,16,"four",320,(1.5,2.,2.5,3.,4.),("final","new")
    yield "confirm16",56260000,16,"sixteen",320,(-9.05,-8.9,-8.75,-8.6,-8.45),("final","new")
    yield "confirm8",56200000,32,"anchor",320,(-4.9,-4.75,-4.6,-4.45,-4.3),("final","new")
    yield "confirm250",56210000,16,"anchor",250,(-5.45,-5.25,-5.05,-4.85),("final","new")
    yield "confirm100",56220000,16,"anchor",100,(-6.,-5.8,-5.6,-5.4),("final","new")
    yield "wide50",56160000,8,"large",300,(-13.5,-13.2,-12.9),("gate_fit","lower","lower_fit")
    yield "wide16",56170000,12,"sixteen",320,(-9.,-8.75),("gate_fit","lower_fit","final")
    yield "powers",56180000,16,"anchor",320,(-4.8,-4.6),("final","leave_thrice","inner_half","inner_equal","inner_pair")
    yield "checks320",56110000,12,"anchor",320,(-4.,-3.5,-3.),("equal19","equal20","power20","equal20_joint")
    yield "checks100",56120000,12,"anchor",100,(-4.9,-4.4,-3.9),("equal19","equal20")
    yield "gate50",56150000,8,"large",300,(-12.9,-12.6,-12.4),("final","gate","gate_fit")
    yield "gate8",56040000,16,"anchor",320,(-4.7,-4.5),("gate","gate_fit")
    yield "gate16",56060000,12,"sixteen",320,(-8.8,-8.6),("gate","gate_fit")
    yield "inner8",56040000,16,"anchor",320,(-4.7,-4.5),("leave_thrice","fit_uncoded","stage")
    yield "inner4",56050000,10,"four",320,(2.,3.),("leave_thrice","fit_uncoded")
    yield "inner16",56060000,12,"sixteen",320,(-8.8,-8.6),("leave_thrice","fit_uncoded")
    yield "joint8",56040000,16,"anchor",320,(-4.7,-4.5),("fit_joint1",)
    yield "joint4",56050000,10,"four",320,(2.,3.),("fit_joint1",)
    yield "joint16",56060000,12,"sixteen",320,(-8.8,-8.6),("fit_joint1",)
    yield "tight320",56110000,12,"anchor",320,(-4.,-3.5,-3.),("final","equal","strict","strict4","stage")
    yield "tight100",56120000,12,"anchor",100,(-4.9,-4.4,-3.9),("final","equal","strict")
    yield "budget",56080000,16,"anchor",320,(-4.6,-3.5),("final","short","order","ordered_short")
    yield "budget100",56090000,12,"anchor",100,(-5.6,-4.0),("final","ordered_short")
    yield "soft8",56040000,16,"anchor",320,(-4.7,-4.5),("final","li","second_axis","bp_axis")
    yield "soft4",56050000,10,"four",320,(2.,3.),("final","li","second_axis")
    yield "soft16",56060000,12,"sixteen",320,(-8.8,-8.6),("final","li","second_axis")
    yield "tails",56010000,96,"anchor",320,(-4.6,-4.4),("final","equal","middle")
    yield "retry",56020000,24,"anchor",320,(-4.7,-4.5),("final","width")


def tasks(name):
    _,offset,n,service,k,grid,arms = next(row for row in panels() if row[0]==name)
    reps = 4 if name in ("banks","bankcontrol") else 1
    public = 6003001 if name=="pilot16" else offset+5000
    return [(offset+i,public+i//reps,service,k,grid,arms) for i in range(n)]


def design(service,arm):
    if service in TRANSFER:
        import predict as g
        bits,n,m,h = TRANSFER[service]
        plan = replace(job.design("anchor","final"),service=g.Service(bits,n,m),quiet=round(n*109/3200),
                       length=h,cutoff=g.gate(m,h))
    else:
        plan = job.design(service,"final")
    if arm in ("flat18","split18"):
        split = .15 if arm=="split18" else 0.
        return replace(plan,spread=0.,mix=((16384,1-split),(16384,1+split)))
    if arm=="pair":
        from shape import match
        return match(plan,1/8)
    if arm in ("lp","lp19"):
        # Fixed output of allocation.py --spacing .0001 at 8 antennas. No runtime calibration.
        plan = replace(plan,spread=0.,mix=((8356,.85),(12097,.9),(12315,1.2)))
        if arm=="lp":
            return plan
        from reliability import allowance
        plan = replace(plan,r=19)
        return replace(plan,allowance=allowance(plan,.02))
    if arm in ("reuse20","filter20"):
        return replace(plan,r=20,spread=0.)
    if arm in ("cert18","cert19"):
        from reliability import allowance
        plan = replace(plan,r=int(arm[-2:]),spread=.375)
        return replace(plan,allowance=allowance(plan,.02))
    if arm in ("narrow18","full20"):
        return replace(plan,r=18,spread=.375) if arm=="narrow18" else replace(plan,r=20)
    if arm in ("new_equal","new_tight"):
        return replace(plan,r=20,spread=0. if arm=="new_equal" else .375)
    if arm in ("lower","lower_fit"):
        edge = (1+np.sqrt(2*plan.service.m/plan.length))**2-1
        return replace(plan,cutoff=edge+.6*(plan.cutoff-edge))
    if arm in ("inner_equal","inner_half","inner_pair"):
        if arm=="inner_pair":
            return replace(plan,spread=0.,mix=((28672,.9),(4096,1.7)))
        return replace(plan,spread=0. if arm=="inner_equal" else .5)
    if arm in ("equal19","equal20","power20","equal20_joint"):
        return replace(plan,r=19 if arm=="equal19" else 20,spread=plan.spread if arm=="power20" else 0.)
    if arm in ("strict","strict4"):
        return replace(plan,spread=0.)
    if arm in ("equal","middle"):
        return replace(plan,spread=0. if arm=="equal" else .375)
    return plan


def decode(frame,arm):
    if arm in ("final","width","equal","middle"):
        return s.run(frame,**job.receiver("width" if arm=="width" else "final"))
    from feedback import run
    if arm.startswith("group"):
        from feedback import proposed
        return proposed(frame,group=int(arm[5]),ridge=arm.endswith("ridge"))
    if arm=="direct":
        from feedback import proposed
        return proposed(frame,all_masks=True)
    if arm in ("cert18","cert19","lp19"):
        from feedback import proposed
        return proposed(frame,profile=True)
    if arm in ("cache","profile","reduced","reuse20","filter20"):
        from reliability import allowance
        mode = "plain" if arm in ("cache","profile","reduced") else "leave_thrice"
        budget = 2560 if arm=="profile" else allowance(frame.design,.02)
        return run(frame,mode=mode,budget=budget,ordered=True,cache=True,profile=arm in ("profile","reduced","filter20"))
    if arm in ("new","new_equal","new_tight","narrow18","full20","ridge","pair","lp","flat18","split18"):
        from feedback import proposed
        return proposed(frame,ridge=arm=="ridge")
    if arm.startswith("inner_"):
        return run(frame,mode="leave_thrice")
    if arm in ("lower","lower_fit"):
        return run(frame,mode="plain" if arm=="lower" else "fit_joint1",direct=True)
    if arm in ("equal19","equal20","power20","equal20_joint"):
        from reliability import allowance
        mode = "fit_joint1" if arm=="equal20_joint" else "plain"
        return run(frame,mode=mode,budget=allowance(frame.design,.02),ordered=True)
    if arm in ("gate","gate_fit"):
        return run(frame,mode="plain" if arm=="gate" else "fit_joint1",direct=True)
    if arm in ("strict","strict4","stage"):
        from reliability import allowance
        return run(frame,mode="plain",budget=allowance(frame.design,.02),ordered=True,head=4 if arm!="strict" else 32)
    if arm in ("short","order","ordered_short"):
        from reliability import allowance
        budget = allowance(frame.design,.02) if arm.endswith("short") else 2560
        return run(frame,mode="plain",budget=budget,ordered=arm.startswith("order"))
    return run(frame,mode=arm)


def cases(grid,arms):
    if isinstance(grid,dict):
        if set(grid)!=set(arms):
            raise ValueError("Missing energy grid")
        return [(a,x) for a in arms for x in grid[a]]
    return [(arm,db) for db in grid for arm in arms]


def simulate(task):
    seed,public,service,k,grid,arms = task
    if arms==("paper",):
        points = [(3200,k,50,x,"rayleigh",arms) for x in grid]
        rows = job.compare.evaluate(seed,public,points)
        job.compare.check(rows,seed,public,points)
        for r in rows:
            r.update(public=public,service=service,**score(s.words(seed,k,100),r["action"]))
        return rows
    bank = s.geometry(design(service,arms[0]),public)
    books = {}
    for arm in arms:
        if arm.startswith("group"):
            from scramble import grouped
            bits = int(arm[5])
            if bits not in books:
                books[bits] = grouped(bank,bits)
            books[arm] = books[bits]
    if "group2_ridge" in arms or "cert19" in arms:
        import soft
        soft.build()
    work = cases(grid,arms)
    rows = []
    for i in np.random.default_rng(seed).permutation(len(work)):
        arm,db = work[i]
        plan = design(service,arm)
        book = replace(books.get(arm,bank),energy=s.energy(plan),r=plan.r)
        obs,truth,v = s.transmit(plan,book,seed,k,db)
        start = perf_counter()
        cpu = process_time()
        result,meta = decode(obs,arm)
        cpu = process_time()-cpu
        seconds = perf_counter()-start
        scores = score(truth,list(result))
        rows.append(dict(seed=seed,public=public,service=service,k=k,m=plan.service.m,db=db,arm=arm,seconds=seconds,
                         action=list(result),noise_ratio=meta["vhat"]/v,cpu=cpu,**scores,**meta))
    return rows


def score(truth,action):
    sent,got = Counter(truth),Counter(action)
    miss = sum(w not in got for w in truth)
    false = (got-sent).total()
    return dict(miss=miss,false=false,combined=miss/max(1,len(truth))+false/max(1,len(action)))


def save(args):
    folder,task = args
    path = folder/f"{task[0]}.json"
    if not path.exists():
        rows = simulate(task)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows,allow_nan=False,default=lambda x:x.item()))
        tmp.replace(path)
    return path.stem


def read(name):
    return [r for path in sorted((OUT/name).glob("*.json")) for r in json.loads(path.read_text())]


def report(rows):
    print("service K dB arm frames combined% false% severe average_opening seconds")
    for key in sorted(set((r["service"],r["k"],r["db"],r["arm"]) for r in rows)):
        group = [r for r in rows if (r["service"],r["k"],r["db"],r["arm"])==key]
        print(*key,len(group),round(100*np.mean([r["combined"] for r in group]),3),
              round(100*np.mean([r["false"]/max(1,len(r["action"])) for r in group]),3),
              sum(2*r["miss"]>=r["k"]>0 for r in group),round(np.mean([r["rounds"][0][1] for r in group]),2),
              round(np.mean([r["seconds"] for r in group]),2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panels",nargs="+")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--read",action="store_true")
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    for name in ([p[0] for p in panels()] if args.panels==["all"] else args.panels):
        if not args.read:
            folder = OUT/name
            folder.mkdir(exist_ok=True,parents=True)
            with ProcessPoolExecutor(args.workers,initializer=job.compare.build_worker) as pool:
                for i,done in enumerate(pool.map(save,[(folder,t) for t in tasks(name)[:args.limit]])):
                    if i%5==0:
                        print(name,i+1,done,flush=True)
        report(read(name))
