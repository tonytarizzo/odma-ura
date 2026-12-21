"""Paired energy summaries and compact plots. Write only to ignored results directories."""
from argparse import ArgumentParser
from csv import DictWriter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

import measure
import trials as t

STYLE = {
    "final":("Job 054","#496584","o"),
    "new":("Job 056 · same encoder","#00796B","D"),
    "paper":("Local pilot","#BB6128","^"),
    "new_tight":("Narrower powers · 20-bit tag","#7D519F","s"),
    "cert19":("Narrower powers · 19-bit tag","#7D519F","s"),
    "lp":("Three levels","#B55575","P"),
    "lp19":("Three levels · 19-bit tag","#B55575","P"),
    "ridge":("Regularized fit","#00796B","D"),
    "group2_ridge":("Shared placements","#7D519F","s"),
}


def local():
    for names in ("confirm4","repeat4","confirm8","confirm16","confirm100 control10","confirm250","six","twelve","short","long",
                  "old50 new50 pilot50 ridge50 ridgecurve fast50","reliable100 control100 cert100 lowend lp19low",
                  "reliable250 certmid cert18mid midend lp19mid","reliable320 control2 cert320 certedge lp19high"):
        key = names.split()[0]
        rows = [r for a in names.split() for r in measure.archive(a)]
        target = .02 if key.startswith("reliable") else .05 if key=="old50" else .10
        yield key,rows,target


def sent(rows):
    if rows[0]["arm"]=="paper":
        return 1.
    plan = t.design(rows[0]["service"],rows[0]["arm"])
    energy = t.s.energy(plan)
    if not np.isclose(energy.mean(),1.,rtol=0,atol=1.e-12):
        raise ValueError("Unnormalized public energy")
    labels = [w>>plan.payload for r in rows for w in t.s.words(r["seed"],r["k"],plan.service.bits)]
    return float(energy[labels].mean())


def tables(sets,folder):
    folder.mkdir(parents=True,exist_ok=True)
    points,thresholds = [],[]
    for panel,(rows,target) in sets.items():
        curves = measure.curves(rows,target)
        base = curves["final"]
        for arm,(grid,means,lo,mid,hi) in curves.items():
            subset = [r for r in rows if r["arm"]==arm]
            n = len(subset)//len(grid)
            mean_energy = sent([r for r in subset if r["db"]==grid[0]])
            attrs = dict(panel=panel,k=subset[0]["k"],antennas=subset[0]["m"],arm=arm,frames=n,mean_energy=mean_energy)
            left,right = (0.,0.) if arm=="final" else t.job.summary.interval(base[2]-hi,base[4]-lo)
            thresholds.append(dict(**attrs,target=target,db=mid[0],left=lo[0],right=hi[0],gain=base[3][0]-mid[0],
                                   gain_low=left,gain_high=right))
            for x,y in zip(grid,means):
                part = [r for r in subset if r["db"]==x]
                points.append(dict(**attrs,db=x,combined=y,miss=np.mean([r["miss"]/max(1,r["k"]) for r in part]),
                                   false=np.mean([r["false"]/max(1,len(r["action"])) for r in part]),
                                   severe=sum(2*r["miss"]>=r["k"]>0 for r in part),
                                   seconds=np.mean([r["seconds"] for r in part])))
    for name,items in (("points",points),("thresholds",thresholds)):
        with (folder/f"{name}.csv").open("w",newline="") as dest:
            writer = DictWriter(dest,fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)
    return thresholds


def axes(title,subtitle,n):
    fig,axes = plt.subplots(1,n,figsize=(4.55*n+.8,4.55))
    fig.subplots_adjust(left=.65/fig.get_figwidth(),right=.976,top=.74,bottom=.16,wspace=.21)
    fig.text(.03,.915,title,weight="bold",color="#19354B",size=16)
    fig.text(.03,.84,subtitle,color="#516576",size=10)
    for ax in axes:
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#C6D0D5")
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.grid(axis="y",color="#E1E9E9")
        ax.set_axisbelow(True)
    return fig,axes


def plot(sets,labels,dest,title,subtitle):
    fig,panel = axes(title,subtitle,len(labels))
    panel[0].set_ylabel("Mean combined error (%)",fontsize=10)
    for ax,(key,label,arms) in zip(panel,labels):
        rows,target = sets[key]
        curves = measure.curves(rows,target)
        ax.set_title(label,loc="left",weight="bold",size=11)
        ax.axhline(100*target,color="#6A7F83",ls="--",lw=1.1)
        for a in arms:
            name,color,mark = STYLE[a]
            x,y,_,mid,_ = curves[a]
            ax.plot(x,100*y,marker=mark,color=color,label=name,lw=1.7,ms=4.6)
            if np.isfinite(mid[0]):
                ax.vlines(mid[0],0,100*target,lw=1.2,color=color,linestyle=":")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel(r"Transmit $E_b/N_0$ (dB)",size=10)
        ax.legend(frameon=False,fontsize=8,loc="upper right")
    fig.savefig(dest,dpi=168)
    plt.close(fig)


def before_terminal(rows):
    clean = []
    for r in rows:
        if r["arm"]=="new":
            plan = t.design(r["service"],"new")
            words = t.s.words(r["seed"],r["k"],plan.service.bits)
            action = r["action"][:len(r["action"])-len(r["terminal"])]
            clean.append({**r,**t.score(words,action),"action":action,"arm":"before"})
    return clean


def choices():
    panels = {}
    for names in ("confirm100 control10 pair100 lp100 tightlow bothlow narrow100","confirm250 pair250 lp250 tight250 bothmid narrow250",
                  "confirm8 pair8 lp320 tight10 highend bothhigh narrow320","banks bankcontrol"):
        key = names.split()[0]
        rows = [r for a in names.split() for r in measure.archive(a)]
        goal = .02 if key=="banks" else .10
        panels[key] = rows,goal
        print(key)
        measure.compare(rows,goal,"final")
    for key,rows,target in local():
        if target==.02:
            panels[key] = rows,target
    stats = tables(panels,t.OUT/"choices")
    fig,pair = axes("One public power table across three loads",
                    "8 antennas   /   Energy saving relative to Job 054   /   Above zero uses less transmit energy",2)
    for ax,target in zip(pair,(.10,.02)):
        ax.set_title(f"{int(target*100)}% combined error",loc="left",size=11,weight="bold")
        ax.axhline(0,color="#7A8D94",lw=1.)
        for arm in ("new","lp19","cert19"):
            name,color,marker = STYLE[arm]
            sub = sorted([r for r in stats if r["arm"]==arm and r["target"]==target and r["panel"]!="banks"],key=lambda r:r["k"])
            ax.plot([r["k"] for r in sub],[r["gain"] for r in sub],marker=marker,label=name,c=color,lw=1.6)
        ax.set_xticks([100,250,320])
        ax.set_xlabel("Active devices")
        ax.set_ylim(-.5,.65)
        ax.legend(frameon=False,loc="lower left",fontsize=8)
    pair[0].set_ylabel("Saving in required energy (dB)")
    fig.savefig(t.OUT/"choices/powers.png",dpi=168)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--choices",action="store_true")
    args = parser.parse_args()
    if args.choices:
        choices()
        return
    if args.replay:
        import replay
        panels = {}
        for key,tasks in replay.selections():
            if key=="anchor0":
                continue
            large = key.startswith("large")
            arms = ("new","fast") if large else ("new","lp") if key.startswith("anchor") else ("new",)
            panels[key] = replay.matched(tasks,arms),.05 if large else .10
        stats = tables(panels,t.OUT/"matched54")
        fig,pan = axes("Same public installations as Job 054",
                       "100 bits   /   3,200 complex uses   /   independent Rayleigh channels   /   lower is better",2)
        for ax,m in zip(pan,(8,50)):
            ax.set_title(f"{m} antennas   ·   {10 if m==8 else 5}% combined error",size=11,loc="left",weight="bold")
            for a in (("paper","final","new","lp") if m==8 else ("paper","final","new")):
                name,color,mark = STYLE[a]
                use = [r for r in stats if r["antennas"]==m and r["arm"]==a]
                ax.plot([r["k"] for r in use],[r["db"] for r in use],color=color,marker=mark,label=name,lw=1.7,ms=5)
            ax.set_xlabel("Active devices")
            ax.legend(frameon=False,fontsize=8,loc="upper left")
        pan[0].set_ylabel(r"Required $E_b/N_0$ (dB)")
        pan[1].set_xticks([200,300])
        pan[1].set_ylim(top=-11.95)
        fig.savefig(t.OUT/"matched54/energy.png",dpi=168)
        plt.close(fig)
        for k,(rows,goal) in panels.items():
            print(k)
            measure.compare(rows,goal,"new")
        return
    panels = {k:(rows,target) for k,rows,target in local()}
    tables(panels,t.OUT)
    for key,(rows,target) in panels.items():
        result = measure.curves(rows+before_terminal(rows),target)
        print(key,"054, before final review, 056",np.round([result[a][3][0] for a in ("final","before","new")],3))
    labels = [("confirm8","8 antennas   ·   320 devices   ·   10%",("final","new")),
              ("reliable320","8 antennas   ·   320 devices   ·   2%",("final","new","cert19")),
              ("old50","50 antennas   ·   300 devices   ·   5%",("paper","final","ridge","group2_ridge"))]
    plot(panels,labels,t.OUT/"curves.png","Where does the energy saving come from?",
         "Fresh paired frames   /   100 bits in 3,200 complex uses   /   Dotted lines mark the last crossing of the error target.")


if __name__=="__main__":
    main()
