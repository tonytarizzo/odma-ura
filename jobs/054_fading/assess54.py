"""Rescore paired design studies. Export per-node evidence, censored crossings and paired differences."""
import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

import bench54 as b
import predict as g
from summary import crossing, report


def outcomes(r):
    k = r["k"]
    miss = r["miss"]/max(1,k)
    false = r["false"]/max(1,r["length"])
    values = dict(combined=r["membership"]/max(1,k)+false,miss=miss,false=false,severe=k>0 and 2*r["miss"]>=k,
                  any_output=r["length"]>0,first=r["first_ok"],calls=r["calls"],seconds=r["seconds"],setup=r["setup"],
                  mean_energy=r["sent"]/max(1,k))
    if r["arm"]!="paper":
        values.update(exhausted=r["exhausted"],work=r["spent"],noise_mae=abs(r["noise_ratio"]-1),count_mae=abs(r["estimate"]-k))
    return values


def matched(data):
    """Extend the earlier local paper comparison using its exact seeds and verified actions."""
    import pbs
    folder = pbs.local_folder()
    if not folder.is_dir():
        raise FileNotFoundError(f"paper_match needs the local confirmation at {folder}. See design.md.")
    old = []
    for task in pbs.schedule(5470001):
        seed,_,points = task
        n,k,m,_,law,_ = points[0]
        if (n,m,law)!=(3200,8,"rayleigh") or b.d.words(seed,k,100)!=b.compare.f.words(seed,k):
            raise ValueError("Incompatible reference panel")
        old.extend(pbs.read(folder,task))
    def draws(rows):
        return {(r["seed"],r["bank"],r["k"],r["law"]) for r in rows}
    if draws(data)!=draws(old):
        raise ValueError("Mismatched reference frames")
    return data+old


def summarize(panel,draws=2000):
    data = b.read(panel)
    if panel=="paper_match":
        data = matched(data)
        targets = dict.fromkeys(("rule","half","equal","paper"),.10)
    else:
        targets = {arm:p.service.target for arm,p in b.stage(panel)[3].items()}
    rows = defaultdict(lambda:defaultdict(dict))
    for r in data:
        rows[r["law"],r["k"]][r["arm"],r["db"]][r["seed"]] = outcomes(r)
    nodes,energy = [],[]
    for (law,k),groups in sorted(rows.items()):
        seeds = sorted(next(iter(groups.values())))
        n = len(seeds)
        if any(sorted(group)!=seeds for group in groups.values()):
            raise ValueError("Unpaired service panel")
        rng = np.random.default_rng([548400,seeds[0]])
        weights = np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=draws)])/n
        common = dict(panel=panel,law=law,k=k,frames=n)
        curves = defaultdict(dict)
        for arm,target in targets.items():
            grid = sorted(db for a,db in groups if a==arm)
            if not grid:
                continue
            matrix = []
            for db in grid:
                rs = [groups[arm,db][seed] for seed in seeds]
                mean = {key:np.mean([r[key] for r in rs]) for key in rs[0]}
                nodes.append(dict(**common,arm=arm,db=db,**mean))
                matrix.append(weights@np.array([[r[t] for t in ("combined","miss","false")] for r in rs]))
            if not k:
                continue
            counts = np.stack(matrix,axis=1)
            curves["primary"][arm] = crossing(grid,counts[:,:,:1],[target])
            curves["joint"][arm] = crossing(grid,counts[:,:,1:])
        for objective,curve in curves.items():
            info = dict(**common,objective=objective)
            for arm,x in curve.items():
                energy.append(dict(**info,**report(arm,x)))
                if "rule" in curve and arm!="rule":
                    energy.append(dict(**info,**report(arm+"-rule",x,curve["rule"])))
    return nodes,energy


def put(dest,records):
    if records:
        with dest.open("w",newline="") as stream:
            w = csv.DictWriter(stream,fieldnames=dict.fromkeys(key for r in records for key in r))
            w.writeheader()
            w.writerows(records)


def pretty(x):
    if np.isfinite(x["db"]):
        return f'{x["db"]:+.2f}'
    if np.isfinite(x["right"]):
        return f'≤{x["right"]:.2f}'
    if np.isfinite(x["left"]):
        return f'>{x["left"]:.2f}'
    return "open"


def figures(nodes,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import allocation54 as a
    from limits54 import required, polar_miss, detection_miss
    colors = {"equal":"#40556f","half":"#bd6418","rule":"#008674"}
    labels = dict(equal="Equal energy",half="Earlier four levels",rule="Selected split")
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10,
                         "axes.titlelocation":"left","axes.titleweight":"bold","axes.labelcolor":"#26374b"})
    fig,axes = plt.subplots(1,3,figsize=(12,3.85),layout="constrained")
    for ax,k in zip(axes,(100,250,320)):
        data = [x for x in nodes if x["panel"]=="anchor" and x["k"]==k]
        ax.axhline(10,color="#657484",ls="--",lw=1.)
        for arm,color in colors.items():
            xy = [(x["db"],100*x["combined"]) for x in data if x["arm"]==arm]
            ax.plot(*zip(*xy),"o-",ms=4,color=color,label=labels[arm])
        ax.set(title=f"{k} active reports",xlabel="Transmitted $E_b/N_0$ (dB)",ylim=(0,100 if k==320 else 32))
        ax.grid(alpha=.14)
    axes[0].set_ylabel("Mean combined error (%)")
    axes[1].legend(frameon=False,loc="upper right",fontsize=9)
    fig.suptitle("100 bits  ·  3,200 complex uses  ·  8 antennas      |      Dashed line marks 10% error",fontsize=12)
    fig.savefig(dest/"power.png",dpi=165)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10.4,4.3),layout="constrained")
    for arm,plan in b.stage("anchor")[3].items():
        c = [128,256,512]
        vals = [max(required(polar_miss,replace(plan,length=h),320),required(detection_miss,plan,320)) for h in c]
        axes[0].plot(range(3),vals,"o-",label=labels[arm],color=colors[arm])
        x,u,load,eps,_,scale,_ = a.model(plan,.002,(320,))
        w,e = plan.allocation()
        f,h = a.moments(plan.service.m,x,e,u)
        left = f@w
        keep = (left>=eps)&(left<.99)
        axes[1].plot(100*left[keep],1000*scale*(x-load[0]*(h@w))[keep],label=labels[arm],color=colors[arm],lw=2)
    axes[0].set(xticks=range(3),xticklabels=c,title="A   Necessary energy at 10% error",xlabel="Coded symbols per packet",
                ylabel="Lower bound on $E_b/N_0$ (dB)")
    axes[1].set(title="B   Where cancellation can stall",xlabel="Reports still present (%)",ylabel="Tolerable noise × 1,000")
    axes[1].invert_xaxis()
    for ax in axes:
        ax.grid(alpha=.16)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("320 users  ·  8 antennas      |      A uses two converse bounds. B uses the population model at length 256.",fontsize=11)
    fig.savefig(dest/"mechanism.png",dpi=165)
    plt.close(fig)


def deployed(nodes,curves,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(11.,4.35))
    fig.subplots_adjust(left=.075,right=.978,bottom=.17,top=.78,wspace=.26)
    styles = [("half","Earlier four levels","#bc621c","s"),("mix","Optimized fractions","#485c83","^"),
              ("rule","Frozen recommendation","#008574","o")]
    for i,(arm,label,color,marker) in enumerate(styles):
        c = [x for x in curves if x["panel"]=="release" and x["arm"]==arm and x["objective"]=="primary"]
        pos = np.arange(len(c))+(i-1)*.18
        axes[0].vlines(pos,[x["left"] for x in c],[x["right"] for x in c],lw=2,color=color,alpha=.65)
        axes[0].plot(pos,[x["db"] for x in c],marker=marker,ls="none",ms=7,color=color,label=label)
        z = [x for x in nodes if x["panel"]=="release" and x["arm"]==arm and x["k"]==320]
        axes[1].plot([x["db"] for x in z],[x["combined"]*100 for x in z],marker=marker,ms=5,lw=2,color=color)
    axes[0].set(xticks=range(len(c)),xticklabels=[x["k"] for x in c],xlabel="Active reports",
                ylabel="Required transmit $E_b/N_0$ (dB)",ylim=(-5.95,-2.4))
    axes[1].set(xlabel="Transmit $E_b/N_0$ (dB)",ylabel="Combined error (%)",ylim=(0,100))
    axes[1].axhline(10,color="#4d5a66",ls="--",lw=1.1)
    for ax,title in zip(axes,("A   Energy at 10% error","B   Heavy traffic, 320 reports")):
        ax.set_title(title,loc="left",weight="bold",color="#192f3b",pad=9)
        ax.tick_params(labelsize=10)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)
    fig.legend(loc="upper center",ncol=3,frameon=False,fontsize=11)
    fig.savefig(dest/"comparison.png",dpi=175)
    plt.close(fig)


def reference(curves,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(9.,4.2))
    fig.subplots_adjust(left=.093,right=.715,bottom=.15,top=.91)
    markers = b.compare.MARKERS
    ax.plot(list(markers),list(markers.values()),"x",ms=8,mew=2,color="#202636",label="Published Fig. 5 (approx.)")
    for name,desc,c,s in (("paper","Pilot reconstruction","#904357","s"),("equal","Earlier equal energy","#778599","^"),
                          ("half","Earlier four levels","#bc621c","D"),("rule","Frozen recommendation","#008574","o")):
        rows = [r for r in curves if r["panel"]=="paper_match" and r["arm"]==name and r["objective"]=="primary"]
        if [r["k"] for r in rows]!=sorted(markers):
            raise ValueError("Missing reference load")
        ax.plot([r["k"] for r in rows],[r["db"] for r in rows],marker=s,color=c,label=desc,lw=2,
                ls="--" if name in ("half","equal") else "-")
    ax.legend(loc="center left",bbox_to_anchor=(1.,.53),frameon=False,fontsize=10)
    ax.set(xticks=list(markers),xlabel="Active devices",ylabel="Required transmit $E_b/N_0$ (dB)")
    ax.set_title("10% combined error   ·   100 bits   ·   3,200 complex uses   ·   8 antennas",loc="left",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.17)
    fig.savefig(dest/"reference.png",dpi=180)
    plt.close(fig)


def evaluate(panels,dest,check=False):
    dest.mkdir(parents=True,exist_ok=True)
    nodes,curves,forecast = [],[],[]
    if check:
        b.compare.build_worker()
    for name in panels:
        n,c = summarize(name)
        nodes.extend(n)
        curves.extend(c)
        if check and name in b.SERVICES:
            p = b.locked(name)
            pred,_,_ = g.recommend(p.service)
            if p!=pred:
                raise ValueError(f"{name} does not agree with the frozen design calculation")
            loads = sorted({x["k"] for x in c})
            for k,(db,start,severe) in zip(loads,g.thresholds(p,loads,detail=True)):
                forecast.append(dict(panel=name,k=k,predicted=db,start_limited=start,severe=severe))
        if check and name.startswith("mix_"):
            import allocation54 as allocation
            p = b.stage(name)[3]["rule"]
            table,lo,hi,*_ = allocation.solve(p,step=.005)
            if table!=b.stage(name)[3]["mix"].mix or lo>hi+1.e-7:
                raise ValueError(f"{name} failed to reproduce its public table or LP bracket")
        if check and name in ("release","unseen","unseen_twelve","unseen_length","field","sparse","paper_match"):
            p = b.tasks(name)[0][-1]["rule"]
            if g.design(p.service)!=p:
                raise ValueError(f"{name} disagrees with the frozen receiver")
        if check and name.startswith("receiver_"):
            p = b.stage(name)[3]["cov"]
            if g.design(p.service)!=p:
                raise ValueError(f"{name} disagrees with the frozen covariance variant")
        for key in sorted({(x["law"],x["k"]) for x in c}):
            print(name,*key," ".join(f'{x["arm"]} {pretty(x)}' for x in c
                                   if (x["law"],x["k"])==key and x["objective"]=="primary"),flush=True)
    put(dest/"nodes.csv",nodes)
    put(dest/"energy.csv",curves)
    put(dest/"predictions.csv",forecast)
    if check and "anchor" in panels:
        figures(nodes,dest)
    if "release" in panels:
        deployed(nodes,curves,dest)
    if "paper_match" in panels:
        reference(curves,dest)
    print(dest.name,len(panels),"panels",sum(r["frames"] for r in nodes),"decisions")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panels",nargs="*",default=list(b.PANELS))
    parser.add_argument("--check",action="store_true",help="Repeat the selection on independent single-mask data")
    parser.add_argument("--all",action="store_true",help="Audit the standalone studies. Use paper_match for the reference supplement.")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.all:
        for folder,panels in b.PANELS_BY_STUDY.items():
            evaluate(panels.split(),g.OUT/folder,args.check)
    else:
        folder = "assessment" if args.panels==list(b.PANELS) else args.panels[0] if len(args.panels)==1 else "subset"
        evaluate(args.panels,args.out or g.OUT/folder,args.check)
