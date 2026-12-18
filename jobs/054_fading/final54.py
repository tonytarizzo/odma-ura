"""One independent PBS confirmation. All energies and controls for a load travel with the same frame."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import bench54 as b
import compare
import fading as f
import pbs
import service54 as d
import summary


# The transmitter only varies with the service. Extra controls are concentrated where they can change a decision.
def panels():
    yield "anchor",0,12,dict(final=(-5.,))
    yield "anchor",10,12,dict(final=(-6.6,-6.1,-5.6,-5.,-4.4))
    yield "anchor",50,12,dict(final=(-6.3,-5.9,-5.6,-5.3,-4.9))
    yield "anchor",100,16,dict(final=(-6.2,-5.9,-5.6,-5.3,-4.9),equal=(-6.2,-5.9,-5.6,-5.3),paper=(-5.9,-5.6,-5.3,-5.))
    yield "anchor",150,16,dict(final=(-6.,-5.7,-5.4,-5.,-4.7),paper=(-5.5,-5.25,-5.,-4.65))
    yield "anchor",200,16,dict(final=(-5.9,-5.6,-5.3,-5.,-4.6),paper=(-5.1,-4.85,-4.6,-4.2))
    yield "anchor",250,20,dict(final=(-5.7,-5.4,-5.1,-4.9,-4.6,-4.),adaptive=(-5.4,-5.1,-4.9,-4.6),
                               paper=(-4.6,-4.3,-4.1,-4.,-3.7))
    yield "anchor",300,24,dict(final=(-5.4,-5.1,-4.9,-4.65,-4.35,-4.,-3.),paper=(-3.4,-3.,-2.75,-2.5,-2.1))
    grid = (-4.9,-4.7,-4.6,-4.5,-4.4,-4.25,-4.)
    yield "anchor",320,32,dict(final=grid,adaptive=grid,base=(-4.4,-4.25,-4.,-3.6),equal=(-4.4,-4.,-3.6,-3.1,-2.7))
    yield "four",320,12,dict(final=(1.,2.,3.,4.5,7.),width=(1.,2.,3.,4.5,7.))
    grid = (-9.,-8.8,-8.7,-8.6,-8.5,-8.3)
    yield "sixteen",320,16,dict(final=grid,adaptive=grid,width=grid)
    yield "large",200,12,dict(final=(-12.95,-12.7,-12.4,-12.1),paper=(-12.7,-12.4,-12.1))
    yield "large",300,12,dict(final=(-12.9,-12.6,-12.4,-12.1,-11.7),paper=(-12.6,-12.3,-12.1,-11.8,-11.4))


def schedule():
    return [(5970001+100*j+i,5980001+i,service,k,grid) for j,(service,k,n,grid) in enumerate(panels()) for i in range(n)]


@lru_cache
def design(service,arm):
    # Explicit frozen choices. No isolated-mask simulation or mutable calibration files on PBS.
    p = replace(b.locked(service),score="scatter",limit=1024,passes=20 if service=="large" else 32)
    return replace(p,spread=0.) if arm=="equal" else p


def receiver(arm):
    if arm not in ("base","adaptive","final","equal","width"):
        raise ValueError(arm)
    return dict(combine=None if arm=="base" else "adaptive",review=arm!="base",
                resume="width" if arm=="width" else arm in ("final","equal"))


def release():
    digest = sha256(pbs.release().encode())
    for path in ("final54.py","bench54.py","predict.py","service54.py","array54.py","refine54.py"):
        digest.update(sha256((f.JOB/path).read_bytes()).digest())
    return digest.hexdigest()


def reference(task):
    _,_,service,k,grid = task
    m = design(service,"final").service.m
    return [(3200,k,m,db,"rayleigh",("paper",)) for db in grid.get("paper",())]


def simulate(task):
    seed,public,service,k,grid = task
    start = perf_counter()
    bank = d.geometry(design(service,"final"),public)
    setup = perf_counter()-start
    work = [(arm,db) for arm,levels in grid.items() if arm!="paper" for db in levels]
    rows = []
    for i in np.random.default_rng(seed).permutation(len(work)):
        arm,db = work[i]
        p = design(service,arm)
        book = replace(bank,energy=d.energy(p))
        obs,truth,v = d.transmit(p,book,seed,k,db)
        start = perf_counter()
        result,meta = d.run(obs,**receiver(arm))
        seconds = perf_counter()-start
        sent = Counter(truth)
        extra = meta.pop("extra",[])
        rows.append(dict(seed=seed,bank=public,service=service,k=k,m=p.service.m,n=p.service.n,law="rayleigh",db=db,arm=arm,
                         plan=b.identity(p),receiver=receiver(arm),seconds=seconds,setup=setup,action=list(result),extra=extra,
                         miss=(sent-result).total(),false=(result-sent).total(),membership=sum(x not in result for x in truth),
                         length=result.total(),noise_ratio=meta["vhat"]/v,sent=float(book.energy[[x>>p.payload for x in truth]].sum()),
                         **meta))
    del obs,book,bank
    return rows+compare.evaluate(seed,public,reference(task))


def check(rows,task):
    seed,public,service,k,grid = task
    if Counter((r['arm'],r['db']) for r in rows)!=Counter((a,x) for a,levels in grid.items() for x in levels):
        raise ValueError("Missing, repeated or unexpected arm and energy")
    control = [r for r in rows if r['arm']=="paper"]
    compare.check(control,seed,public,reference(task))
    words = d.words(seed,k,100)
    if words!=f.words(seed,k):
        raise ValueError("Different source realizations")
    truth = Counter(words)
    shared = Counter(x>>85 for x in words)
    m = design(service,"final").service.m
    weakest = np.argsort(np.sum(f.channels(seed,k,m,"rayleigh")**2,axis=1))[:k//10]
    for r in rows:
        r["weakest"] = sum(words[i] not in r["action"] for i in weakest)
        r["collided"] = sum(x not in r["action"] and shared[x>>85]>1 for x in words)
        if r['arm']=="paper":
            if "receiver" in r or any(v!=1 for v in Counter(r["action"]).values()):
                raise ValueError("Invalid reference reports")
            continue
        arm = r["arm"]
        p = design(service,arm)
        contract = (seed,public,service,k,p.service.m,3200,"rayleigh",b.identity(p),receiver(arm))
        if tuple(r[x] for x in ("seed","bank","service","k","m","n","law","plan","receiver"))!=contract:
            raise ValueError("Different installation, frame or receiver")
        action,extra = Counter(r["action"]),Counter(r["extra"])
        scores = ((truth-action).total(),(action-truth).total(),sum(w not in action for w in words),action.total())
        if scores!=(r["miss"],r["false"],r["membership"],r["length"]):
            raise ValueError("Actions do not match scores")
        primary = action-extra
        masks = {w>>p.payload for w in primary}
        repeated = {w>>p.payload for w in extra}
        if (any(type(w)!=int or not 0<=w<1<<100 or action[w]!=1 for w in action) or action.total()>f.MAX_K
                or primary+extra!=action or len(masks)!=primary.total() or len(repeated)!=extra.total() or not repeated<=masks
                or (extra and (len(masks)<64 or arm=="base" or r["extra"]!=r["action"][-len(extra):]))):
            raise ValueError("Invalid reports or review")
        history = r["rounds"]
        wide = r.get("wide",0)
        width = 256 if arm=="width" else 128
        if (not 1<=len(history)<=p.passes+int(arm!="base") or any(not 0<=a<=c for c,a in history)
                or sum(c for c,_ in history)!=r["calls"] or (0 if r["veto"] else sum(a for _,a in history))!=r["length"]
                or not 0<=wide<=min(32768//width,r["calls"]) or (wide and (not receiver(arm)["resume"] or not r["enabled"]))
                or (width==128 and wide%2!=0)
                or not 0<=r.get("added",0)<=wide*width//256 or not 0<=r["spent"]<=p.allowance
                or not 0<=r["tested"]<=32*r["calls"]+(width-32)*wide):
            raise ValueError("Invalid cancellation or check accounting")
        expected = d.energy(p)[[x>>p.payload for x in words]]
        v = .005*10**(-r["db"]/10)
        if (not np.isclose(expected.sum(),r["sent"],rtol=0.,atol=1.e-9) or not np.isfinite(r["raw"])
                or int(np.clip(np.rint(r["raw"]),0,f.MAX_K))!=r["estimate"] or not 0<r["noise_ratio"]<np.inf
                or not np.isclose(r["noise_ratio"],r["vhat"]/v) or not 0<r["seconds"]<np.inf or not 0<r["setup"]<np.inf):
            raise ValueError("Invalid energy, estimate or time")
        r["first_ok"] = sum(x in truth for x in r["action"][:history[0][1]])
        r["review_ok"] = sum(x in truth for x in r["extra"])
        r["levels"] = np.stack([np.histogram([x>>p.payload for x in group],[0,10924,16385,21846,f.P])[0]
                                for group in (words,(truth-action).elements())])
    return rows


def read(dest,task,code):
    path = dest/f"{task[0]}.json"
    item = json.loads(path.read_text())
    if item["release"]!=code:
        raise ValueError(f"Stale task {path}")
    return check(item["rows"],task)


def trial(dest,task,code):
    dest.mkdir(exist_ok=True,parents=True)
    path = dest/f"{task[0]}.json"
    if path.exists():
        read(dest,task,code)
        print("Verified existing task",path)
        return
    with TemporaryDirectory(prefix="ura54-") as tmp:
        pbs.build(tmp)
        rows = simulate(task)
    data = json.dumps(dict(release=code,rows=rows),allow_nan=False)
    check(rows,task)
    temp = path.with_suffix(".tmp")
    temp.write_text(data)
    temp.replace(path)
    print(path,len(rows),"decisions",round(sum(r["seconds"] for r in rows),1),"receiver seconds")


def plot(nodes,thresholds,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(ax,right) = plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={"width_ratios":[1.17,1.]})
    fig.subplots_adjust(left=.08,right=.975,top=.73,bottom=.18,wspace=.28)
    fig.text(.03,.91,"Energy needed for 100-bit reports",size=17,weight="bold",color="#183549")
    fig.text(.03,.833,"3,200 complex uses   /   8 independent Rayleigh antennas   /   10% combined error",color="#546778")
    for a in (ax,right):
        a.grid(axis="y",color="#dfe7e9")
        a.spines[["top","right","left"]].set_visible(False)
        a.tick_params(length=0,pad=5)
        a.set_axisbelow(True)
    for arm,color,label in [("final","#008271","Final"),("base","#445c89","Baseline"),("paper","#804b84","Local pilot control")]:
        rows = sorted((r for r in thresholds if r["target"]=="sum10" and r["m"]==8 and r["arm"]==arm),key=lambda r:r["k"])
        if not rows or (arm=="base" and len(rows)==1):
            continue
        ax.plot([r["k"] for r in rows],[r["db"] for r in rows],"o-",color=color,ms=4,label=label)
        for r in rows:
            if np.isfinite(r["db"]):
                ax.vlines(r["k"],r["left"],r["right"],color=color,alpha=.55)
            else:
                above = np.isposinf(r["right"])
                ax.scatter(r["k"],r["left"] if above else r["right"],marker="^" if above else "v",color=color)
    ax.plot(list(compare.MARKERS),list(compare.MARKERS.values()),"x--",color="#bb6c35",label="Published Fig. 5 (approx.)")
    ax.set(xlabel="Active devices",ylabel="Required transmit $E_b/N_0$ (dB)")
    ax.set_title("Last crossing and sampled bracket",loc="left",size=11,weight="bold")
    load = max(r["k"] for r in nodes if r["m"]==8)
    right.set_title(f"{load} devices  /  combined error (%)",loc="left",size=11,weight="bold")
    for arm,label,c in [("base","Baseline","#445c89"),("adaptive","Previous","#cc7d43"),
                        ("final","Final","#008271"),("equal","Equal energy","#9179ab"),("paper","Local pilot","#804b84")]:
        rows = sorted((r for r in nodes if r["k"]==load and r["m"]==8 and r["arm"]==arm),key=lambda r:r["db"])
        if rows:
            right.plot([r["db"] for r in rows],[100*r["combined"] for r in rows],"o-",ms=4,label=label,color=c)
    right.axhline(10,color="#7b8387",ls="--",lw=1.)
    right.set_xlabel("Transmit $E_b/N_0$ (dB)")
    for a in (ax,right):
        if a.lines and a.get_legend_handles_labels()[0]:
            a.legend(frameon=False,fontsize=8)
    fig.savefig(dest/"energy.png",dpi=180)
    plt.close(fig)


def merge(dest,jobs,code):
    rows = [row for task in jobs for row in read(dest,task,code)]
    nodes,_,crossings = summary.summarize(rows,dest,verbose=False)
    plot(nodes,crossings,dest)
    (dest/"manifest.json").write_text(json.dumps(dict(release=code,tasks=jobs,approx_fig5=compare.MARKERS)))
    print(dest,len(rows),"decisions",len(nodes),"nodes")
    for r in crossings:
        if r["target"]==("sum5" if r["m"]==50 else "sum10"):
            print(r["m"],r["k"],r["arm"],"dB, bracket",*[round(r[x],3) for x in ("db","left","right")])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","manifest","smoke","run","merge"))
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--release")
    args = parser.parse_args()
    jobs,code = schedule(),release()
    if args.release is not None and code!=args.release:
        raise SystemExit("054 sources changed since submission")
    dest = f.OUT/"cluster"/code
    if args.stage=="plan":
        total = sum(len(levels) for *_,grid in jobs for levels in grid.values())
        print(len(jobs),"array tasks plus analysis,",total,"decisions",dest)
        for service,k,n,grid in panels():
            p = design(service,"final")
            print(f"M={p.service.m:2} K={k:3} target={p.service.target:.0%} frames={n:2}",grid)
    elif args.stage=="manifest":
        print(len(jobs),code)
    elif args.stage=="smoke":
        with TemporaryDirectory(prefix="check54-") as tmp:
            task = (5960001,5961001,"anchor",64,dict(final=(-5.4,-4.5),adaptive=(-5.4,),paper=(-5.4,-4.5)))
            trial(Path(tmp),task,code)
            trial(Path(tmp),task,code)
            merge(Path(tmp),[task],code)
            for r in read(Path(tmp),task,code):
                print(r["arm"],r["db"],"missed",r["miss"],"false",r["false"],"wide lists",r.get("wide",0))
    elif args.stage=="run":
        if args.release is None or not 1<=args.index<=len(jobs):
            raise SystemExit("Require release and valid one-based array index")
        trial(dest,jobs[args.index-1],code)
    else:
        merge(dest,jobs,code)


if __name__=="__main__":
    main()

