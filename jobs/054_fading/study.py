"""Matched one-frame experiments for 054. All simulation truth stays here, except named oracle controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

import fading as f
import pilot

GRIDS = {1:(11.5,12.5,13.5,14.5), 2:(4.,5.,6.,7.), 4:(-1.5,-.75,0.,.75), 8:(-5.75,-5.,-4.25,-3.5)}
PAIR = ("axis","pilot")
LEVELS = ("rate","half","shelf18")
OUT = f.OUT/"local"


def plan(panel):
    if panel=="stress":
        pts = [(250,8,db,law,("half",)) for law in ("shadow","corr70") for db in (-3.,-2.,-1.,0.,1.)]
        return [(s,s,pts,3200) for s in range(5438001,5438017)]
    if panel=="confirm":
        pts = [(k,8,-3.,"rayleigh",("half",)) for k in (0,5,100,200,250,300,320)]
        pts += [(250,8,-3.,law,("half",)) for law in ("corr70","shadow")]
        return [(s,5436000,pts,3200) for s in range(5436001,5436025)]
    if panel=="amplitude":
        pts = [(250,1,db,law,("rate","half")) for law,db in [("phase",2.5),("gain10",2.5),("gain25",4.5),("rayleigh",13.5)]]
        return [(s,5437000,pts) for s in range(5437001,5437017)]
    if panel == "contrast":
        pts = [(k,8,db,"rayleigh",LEVELS) for k,db in [(200,-4.6),(250,-4.),(320,-3.)]]
        return [(s,s,pts,3200) for s in range(5434001,5434017)]
    if panel == "spread":
        pts = [(250,m,db,"rayleigh",LEVELS) for m,db in [(4,-.75),(8,-5.)]]
        return [(s,s,pts) for s in range(5435001,5435017)]
    if panel == "power":
        pts = [(k,8,db,"rayleigh",("rate","shelf18")) for k,db in [(200,-4.6),(250,-4.),(300,-3.5),(320,-3.)]]
        pts.append((250,8,-3.,"corr70",("rate","shelf18")))
        return [(s,s,pts,3200) for s in range(5432001,5432025)]
    if panel == "longpower":
        pts = [(250,m,db,"rayleigh",("rate","shelf18")) for m,db in [(1,13.5),(4,-.75),(8,-5.)]]
        return [(s,s,pts) for s in range(5433001,5433017)]
    if panel == "light":
        return [(s,s,[(5,8,3.,"rayleigh",("rate","crc20"))],3200) for s in range(5431001,5431065)]
    if panel == "installation":
        points = [(250,4,0.,law,("rate",)) for law in ("rayleigh","corr70","common","shadow")]
        points += [(250,1,10*np.log10(4.),"rayleigh",("rate",))]
        return [(s,5429000,points) for s in range(5429001,5429017)]
    if panel == "load":
        points = [(k,8,-3.,"rayleigh",("rate",)) for k in (0,1,10,100,200,250,300,320)]
        points += [(250,8,-3.,law,("rate",)) for law in ("shadow","corr70")]
        return [(s,5430000,points,3200) for s in range(5430001,5430017)]
    if panel == "curves":
        points = [(250,m,db,"rayleigh",PAIR) for m,grid in GRIDS.items() for db in grid]
        points.append((300,1,10.,"rayleigh",PAIR))
        return [(s,s,points) for s in range(5420001,5420025)]
    if panel == "transfer":
        points = [(250,1,db,law,("axis",)) for law,db in [("unit",2.5),("phase",2.5),("gain10",2.5),("gain25",4.5)]]
        points += [(320,1,3.5,"unit",("axis",)), (320,4,0.,"rayleigh",("axis",)), (250,4,0.,"shadow",("axis",)),
                   (250,4,0.,"common",("axis",)), (250,4,0.,"rayleigh",("axis",)), (250,1,6.02,"rayleigh",("axis",))]
        points += [(k,4,0.,"rayleigh",("axis",)) for k in (0,1,10,100,249,251)]
        return [(s,s,points) for s in range(5421001,5421017)]
    if panel == "fixed":
        points = [(250,1,2.5,"phase",("axis",)), (250,1,13.5,"rayleigh",("axis",)), (320,4,0.,"rayleigh",("axis",))]
        return [(s,5421999,points) for s in range(5421101,5421117)]
    if panel == "controls":
        points = [(250,1,2.5,"unit",("axis","signed","flat","shelf","crc","noise","csi")),
                  (250,1,2.5,"phase",("axis","flat","csi")), (250,1,4.5,"gain25",("axis","nominal","csi","shelf")),
                  (250,1,13.5,"rayleigh",("axis","flat","csi","crc","shelf")),
                  (250,4,0.,"rayleigh",("axis","csi","shelf","crc","pilot","pilotOnly")),
                  (250,8,-5.,"rayleigh",("axis","csi","narrow","crc","pilot","pilotOnly"))]
        return [(s,s,points) for s in range(5422001,5422013)]
    if panel == "array":
        return [(s,s,[(200,50,-12.4,"rayleigh",("rate","scatter"))],3200) for s in range(5427001,5427009)]
    if panel == "energy":
        grids = {1:(12.,12.75,13.25,13.75,14.5),2:(4.,4.5,5.,5.5,6.),4:(-1.5,-1.,-.75,-.5,-.25,0.,.5),
                 8:(-5.75,-5.25,-5.,-4.75,-4.5,-4.25,-4.)}
        points = [(250,m,db,"rayleigh",("rate","paid")) for m,grid in grids.items() for db in grid]
        points += [(300,1,db,"rayleigh",("rate",)) for db in (9.5,10.,10.5,11.)]
        return [(s,s,points) for s in range(5428001,5428025)]
    if panel == "dense":
        points = [(k,8,db,"rayleigh",("axis","rate","crc20")+(("long",) if k==300 else ()))
                  for k,db in [(200,-4.6),(250,-4.),(300,-3.)]]
        return [(s,s,points,3200) for s in range(5425001,5425017)]
    if panel == "check":
        points = [(250,m,db,"rayleigh",("axis","rate","paid")) for m,db in [(1,13.5),(2,5.),(4,-.75),(8,-5.)]]
        points += [(k,1,db,law,("axis","rate")) for k,db,law in [(250,2.5,"unit"),(250,2.5,"phase"),(250,2.5,"gain10"),
                                                                  (250,4.5,"gain25"),(320,3.5,"unit"),(300,10.,"rayleigh")]]
        return [(s,s,points) for s in range(5426001,5426017)]
    if panel == "short":
        points = [(k,8,db,"rayleigh",("axis",)) for k,db in [(200,-4.6),(250,-4.),(300,-3.)]]
        return [(s,s,points,3200) for s in range(5424001,5424017)]
    if panel == "pairs":
        points = [(k,m,db,"rayleigh",("axis","pairs")) for k,m,db in [(250,1,13.5),(250,1,20.),(300,1,10.),(250,8,-5.)]]
        return [(s,s,points) for s in range(5423001,5423033)]
    if panel == "legacy":
        points = [(250,1,3.,law,("axis","nominal","csi")) for law in ("unit","gain10","gain25")]
        return [(s,s,points) for s in range(5408001,5408009)]
    if panel == "bridge":
        points = [(250,1,3.,law,("rate",)) for law in ("unit","gain10","gain25")]
        return [(s,s,points) for s in range(5408001,5408009)]
    raise ValueError(panel)


def model(arm):
    if arm in ("half","shelf18"):
        return f,dict(tagged=True,spread="rotate",r=18,profile="half" if arm=="half" else "shelf")
    if arm in ("rate","paid","scatter"):
        return (pilot if arm=="paid" else f),dict(tagged=True,spread="rotate",r=18)
    if arm in ("pilot","pilotOnly"):
        return pilot, dict(tagged=True,spread="rotate")
    options = dict(profile="shelf" if arm=="shelf" else "equal",tagged=arm not in ("crc","crc20"),
                   spread="signed" if arm=="signed" else "rotate")
    return f,options


def measure(model, bank, setup, seed, public, k, m, db, law, arm, *, receiver=None):
    obs, labels, h, v = model.transmit(bank,seed,k,db,m,law)
    options = dict(margin=55.)
    if m==50:
        options.update(floor=1.78)
    if arm in (*LEVELS,"paid","long","crc20","scatter"):
        options.update(passes=20)
    if receiver is not None:
        options = receiver
    elif model is pilot:
        options.update(hybrid=arm in ("pilot","paid"))
    elif arm == "scatter":
        options.update(limit=1024,scatter=True)
    elif arm == "pairs":
        options.update(pairs=True)
    elif arm == "csi":
        oracle = {}
        for w,g in zip(labels,h):
            oracle[w>>85] = oracle.get(w>>85,0.)+g
        options.update(oracle=oracle)
    elif arm == "noise":
        options.update(noise=v)
    elif arm == "narrow":
        options.update(limit=1024)
    elif arm == "nominal":
        options.update(nominal=True)
    elif arm == "flat":
        options.update(weighted=False)
    elif arm not in ("axis","shelf","signed","crc","long","crc20",*LEVELS):
        raise ValueError(arm)
    start = perf_counter()
    action,meta = model.run(obs,**options)
    elapsed = perf_counter()-start
    gains = meta.pop("gains")
    truth = Counter(labels)
    prefix = Counter(w>>85 for w in labels)
    missing = truth-action
    returned = action.total()
    index = {w:i for i,w in enumerate(action)}
    correct = [i for i,w in enumerate(labels) if w in index and truth[w]==1]
    nmse = None
    if correct:
        delta = gains[[index[labels[i]] for i in correct]]-h[correct]
        nmse = float(np.sum(delta**2)/np.sum(h[correct]**2))
    power = np.sum(h*h,axis=1)/m
    weakest = np.argsort(power)[:k//10]
    if receiver is not None:
        first = list(action)[:meta["rounds"][0][1]]
        high = {labels[i] for i in np.argsort(-power)[:k//4]}
        meta.update(first_ok=sum(w in truth for w in first),first_high=sum(w in high for w in first),
                    channel_power=float(power.mean()) if k else None)
    return dict(seed=seed,bank=public,n=bank.n,k=k,m=m,db=db,law=law,arm=arm,action=sorted(action.elements()),setup=setup,seconds=elapsed,
                length=returned,miss=missing.total(),false=(action-truth).total(),membership=sum(w not in action for w in labels),
                collided=sum(c for w,c in missing.items() if prefix[w>>85]>1),low=sum(labels[i] not in action for i in weakest),
                sent=float(bank.energy[[w>>85 for w in labels]].sum()),gain_nmse=nmse,noise_ratio=meta["vhat"]/v,**meta)


def worker(task):
    seed, public, points = task[:3]
    n = task[3] if len(task)>3 else f.N
    by_model = {}
    for k,m,db,law,arms in points:
        for arm in arms:
            tx, options = model(arm)
            if n!=f.N:
                if tx is pilot:
                    raise ValueError("Paid control only defined at 30k")
                options.update(n=n,quiet=round(n*1024/f.N))
            by_model.setdefault((tx,tuple(options.items())),[]).append((k,m,db,law,arm))
    rng = np.random.default_rng([54080,seed])
    rows = []
    for j in rng.permutation(len(by_model)):
        (tx,params), work = list(by_model.items())[j]
        start = perf_counter()
        bank = tx.geometry(public,**dict(params))
        setup = perf_counter()-start
        for i in rng.permutation(len(work)):
            rows.append(measure(tx,bank,setup,seed,public,*work[i]))
        del bank
    return rows


def run(panel, workers):
    dest = OUT/panel
    dest.mkdir(exist_ok=True,parents=True)
    tasks = [task for task in plan(panel) if not (dest/f"{task[0]}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for rows in pool.map(worker,tasks):
            seed = rows[0]["seed"]
            file = dest/f"{seed}.json"
            file.with_suffix(".tmp").write_text(json.dumps(rows,allow_nan=False))
            file.with_suffix(".tmp").replace(file)
            print(panel,seed,len(rows),round(sum(r["seconds"] for r in rows),1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    panels = ["curves","transfer","fixed","controls","legacy","bridge","pairs","short","dense","check","array","energy",
              "installation","load","light","power","longpower","contrast","spread","confirm","amplitude","stress"]
    parser.add_argument("panels",nargs="+",choices=panels)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    for panel in args.panels:
        run(panel,args.workers)
