"""Figures for the cold-start study. Numerical tables use evidence.py on the same verified panels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blind import OUT, power
from evidence import load_panel, prior, verify
from experiment import BLIND, CAL, CAP, LEGACY
from peaks import levels

INK, GREEN, GREY, GOLD, BLUE = "#182D3B", "#0B746D", "#738590", "#B66B1A", "#4957A4"
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                     "axes.edgecolor":"#C8D3D7", "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
                     "axes.titleweight":"bold", "axes.titlelocation":"left", "axes.titlepad":9, "legend.frameon":False,
                     "ytick.major.size":0, "pdf.fonttype":42})


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DDE6E9",linewidth=.7)


def packet():
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.25),layout="constrained")
    old = power.powers("new")
    curves = [(old,"049",GREY), (levels("capped",old),"Old ceiling",GOLD),
              (levels("slope",old),"Seven levels",GREEN)]
    for x,name,color in curves:
        e,counts = np.unique(x,return_counts=True)
        share = np.cumsum(counts)/len(x)
        ax = axes[0]
        ax.step(100*np.r_[0,share],np.r_[e,e[-1]],where="post",lw=2.,color=color,label=name)
        ax.set(title="Packet energy by message",xlabel="Placement percentile",ylabel="Energy / design mean",
               xlim=(0,100),ylim=(.57,1.78))
        ax = axes[1]
        used = np.r_[0.,np.cumsum((e*counts)[::-1]/len(x))]
        ratio = e[::-1]/(1.28-used[:-1])
        ax.step(100*np.r_[0,1.-share[::-1][1:],1],np.r_[ratio,ratio[-1]],where="post",lw=2.,color=color)
        ax.set(title="Ideal cancellation, strongest first",xlabel="Fraction already removed (%)",ylabel="Stage ratio",
               xlim=(0,100),ylim=(1.,1.4))
    for ax in axes:
        style(ax)
    axes[0].legend(loc="upper left")
    fig.savefig(OUT/"packet.pdf")
    plt.close(fig)


def curve(ax, rows, name, label, color, limit, metric=0):
    data = [r for r in rows if r["arm"] == name and limit[0] <= r["db"]/100 <= limit[1]]
    dbs = sorted({r["db"] for r in data})
    if not dbs:
        raise ValueError(name)
    x = np.array(dbs)/100
    y = [np.mean([verify(r)[metric] for r in data if r["db"]==d])*100 for d in dbs]
    ax.plot(x,y,color=color,label=label,lw=1.7,marker="o",ms=3.8 if len(x)<12 else 2.)
    style(ax)


def comparisons(latest=False):
    if latest:
        import sweep
        jobs = sweep.plan("paired",[sweep.BLIND])
        matched = sweep.saved("paired","baseline")
        fresh = sweep.saved("fresh","newgrid",[sweep.BLIND,sweep.CAL])
        blind,cal,folder = sweep.BLIND,sweep.CAL,sweep.DATA
    else:
        jobs, matched = load_panel("paired","locked")
        _,fresh = load_panel("fresh","locked")
        blind,cal,folder = BLIND,CAL,OUT
    matched += list(prior(jobs))
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.35),layout="constrained")
    for ax, rates, title, limit in [(axes[0],matched,"48 common 250-user frames",(1.95,2.8)),
                                    (axes[1],fresh,"32 other frames, same waveform",(1.94,2.40))]:
        ax.axhline(5,color=INK,ls="--",lw=.85)
        ax.set(title=title,xlabel=r"Mean $E_b/N_0$ (dB)",ylabel="Missed copies (%)",xlim=limit)
        ax.set_yscale("symlog",linthresh=5)
        ax.minorticks_off()
        ax.set_yticks([0,2,5,10,20,40,80],labels=["0","2","5","10","20","40","80"])
        ax.set_ylim(0,100)
        if ax is axes[0]:
            for name,label,color in [("dec24","DEC-38 +24",GREY),("joint","048",GOLD),("cascade","049",BLUE)]:
                curve(ax,rates,name,label,color,limit)
        else:
            curve(ax,rates,cal,"Supplied variance",BLUE,limit)
        curve(ax,rates,blind,"Estimated variance",GREEN,limit)
        ax.legend(loc="upper right",fontsize=8)
    fig.savefig(folder/"comparison.pdf")
    plt.close(fig)


def recovery():
    import sweep
    from curve_stats import truth
    from blind import radio

    arms = [sweep.BLIND,sweep.CAL]
    saved = sweep.saved("repeat","final",arms)+sweep.saved("confirm","hold",arms)
    rows = sweep.saved("follow","extra",[sweep.DIVERSE])
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.3,3.25),layout="constrained")
    for k,color in zip((250,300,320),(BLUE,GREEN,GOLD)):
        data = [r for r in saved if r["arm"]==sweep.BLIND and r["k"]==k]
        missed = []
        for stage in ("first","before","swapped","stalled","action"):
            errors = [radio.score(truth(r["seed"],k)[0],dict(r.get(stage,r["action"]))) for r in data]
            missed.append(100*np.mean([s["miss"] for s in errors])/k)
        ax.plot(missed,"o-",lw=1.8,ms=4,color=color,label=f"{k} users")
    ax.set(title="Each step on the same 64 frames per load",ylabel="Missed copies (%)",ylim=(0,None))
    ax.set_xticks(range(5),["First\npass","Count\ncheck","Recheck\nwords","Wider\nlist","Restart"])
    ax.legend(fontsize=8,loc="best")
    g = [r for r in rows if r["k"]==320 and r["db"]==350]
    for key,color,label in (("entry",GOLD,"Original"),("action",GREEN,"With second path")):
        errors = [radio.score(truth(r["seed"],320)[0],dict(r[key]))["miss"] for r in g]
        x = (np.arange(320)+1)*100/320
        y = 100*np.mean(np.array(errors)[:,None]>np.arange(320),axis=0)
        bx.step(x,y,where="post",label=label,color=color,lw=1.8)
    bx.set(title="128 other frames at 320 users, 3.50 dB",xlabel="At least this fraction missed (%)",
           ylabel="Frames (%)",xlim=(0,100))
    bx.set_yscale("symlog",linthresh=2)
    bx.set_yticks([0,1,2,5,10,25,50,100],["0","1","2","5","10","25","50","100"])
    bx.set_ylim(0,100)
    bx.legend(fontsize=8)
    for a in (ax,bx):
        style(a)
    fig.savefig(sweep.DATA/"recovery.pdf")
    plt.close(fig)


def transfer():
    arms = [(LEGACY,"14 bits, original",BLUE),(CAP,"15 bits, capped",GOLD),(BLIND,"15 bits, seven levels",GREEN)]
    fig, (left,right) = plt.subplots(1,2,figsize=(9.3,3.5),layout="constrained")
    fresh,loads = [],[]
    for label in ("legacy","locked","ceiling"):
        fresh.extend(load_panel("fresh",label)[1])
        loads.extend(load_panel("range",label)[1])
    for axis in (left,right):
        style(axis)
        axis.axhline(5,color=INK,ls="--",lw=.85)
        axis.set_yscale("symlog",linthresh=5)
        axis.minorticks_off()
        axis.set_yticks([0,2,5,10,20,40],labels=["0","2","5","10","20","40"])
        axis.set_ylim(0,60)
    left.set(title="250 users, matched draws",xlabel=r"Mean $E_b/N_0$ (dB)",ylabel="Missed copies (%)",xlim=(1.94,2.40))
    cells = sorted({(r["k"],r["db"]) for r in loads})
    right.set(title="Four separate operating points",xlabel="Users and mean energy (dB)")
    right.set_xticks(range(len(cells)),[f"{k}\n{db/100:.2f}" for k,db in cells])
    for i,(name,label,color) in enumerate(arms):
        curve(left,fresh,name,label,color,(1.94,2.40))
        rates = [100*np.mean([verify(r)[0] for r in loads if (r["k"],r["db"],r["arm"])==(k,d,name)]) for k,d in cells]
        right.bar(np.arange(len(cells))+.25*(i-1),rates,.22,color=color)
    fig.legend(*left.get_legend_handles_labels(),loc="outside lower center",ncol=3,fontsize=9)
    fig.savefig(OUT/"transfer.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--stability" in sys.argv:
        comparisons(latest=True)
        recovery()
        sys.exit()
    packet()
    if "--packet" not in sys.argv:
        comparisons()
        transfer()
