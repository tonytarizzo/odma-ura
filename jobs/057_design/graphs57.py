"""Receiver curves and matched failure counts from the complete local study."""
from collections import Counter
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyse57 import decisions
from study57 import OUT, s

BLUE,TEAL,GOLD,PURPLE,INK = "#456589","#008476","#BF6325","#8057A5","#172F40"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#BCCAD2",
                     "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,"legend.frameon":False})


def canvas(n,title,size):
    fig,axes = plt.subplots(1,n,figsize=size)
    fig.subplots_adjust(left=.069,right=.98,bottom=.205,top=.77,wspace=.30)
    fig.suptitle(title,x=.028,y=.972,ha="left",weight="bold",fontsize=15)
    for ax in axes:
        ax.grid(axis="y",color="#E0E6EA",lw=.75)
        ax.set_axisbelow(True)
    return fig,axes


def power(rows):
    fig,axes = canvas(3,"Four antennas   /   Power for the whole cancellation process",(13,4.7))
    for ax,target in zip(axes,(.10,.02)):
        ax.set_title(f"Energy for {target:.0%} combined error",loc="left",fontsize=11)
        for arm,label,color,marker in [("fixed","Fixed 054 powers",GOLD,"^"),("limited","Provisioned for 200",PURPLE,"s"),
                                      ("rule","Original calculator",BLUE,"o"),("wide","Two levels for 320",TEAL,"D")]:
            points = [(int(r["panel"][4:]),float(r["db"])) for r in rows if r["panel"] in ("four100","four200","four250","four320")
                      and float(r["target"])==target and r["arm"]==arm and r["db"]]
            if points:
                ax.plot(*zip(*sorted(points)),marker=marker,color=color,label=label,lw=2,ls="--" if arm=="limited" else "-")
        ax.set(xticks=[100,200,250,320],xlabel="Active devices",ylabel=r"Required $E_b/N_0$ (dB)")
    ax = axes[-1]
    ax.set_title("320 devices at 2 dB",loc="left",fontsize=11)
    data = decisions("four320")
    for arm,color in [("rule",BLUE),("wide",TEAL)]:
        accepted = [np.cumsum([v for _,v in r["rounds"]]+[0]*32)[:32] for r in data if r["arm"]==arm and r["db"]==2.]
        ax.plot(np.arange(1,33),np.mean(accepted,axis=0),color=color,lw=2.6)
    ax.set(xlabel="Receiver pass",ylabel="Mean reports accepted",xticks=[1,8,16,24,32],ylim=(0,320))
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc="upper left",bbox_to_anchor=(.021,.902))
    fig.text(.028,.028,"100 bits   ·   3,200 complex uses   ·   054 receiver   ·   Lower energy is better. Only measured crossings are drawn. Stopped frames retain their last count.",fontsize=9)
    fig.savefig(OUT/"power.png",dpi=160)
    plt.close(fig)


def repeats(rows):
    fig,(ax,bx) = canvas(2,"One Rayleigh antenna   /   Recovering repeated placements",(10.8,4.8))
    fig.subplots_adjust(wspace=.32,left=.082)
    ax.set_title("300 devices across 96 fresh frames",loc="left",fontsize=11)
    styles = [("rule","Original",BLUE,"o"),("review","Revisit",GOLD,"^"),("resume","Revisit + pairs + cleanup",TEAL,"D"),
              ("yan","Yan adaptation",PURPLE,"s")]
    ax.axhline(2,color=INK,lw=1,ls=":")
    for arm,label,color,marker in styles:
        pts = sorted((float(r["db"]),100*float(r["combined"])) for r in rows
                     if r["panel"]=="repeatcheck" and r["arm"]==arm and 16<=float(r["db"])<=20)
        ax.plot(*zip(*pts),color=color,marker=marker,label=label,lw=2,ls="--" if arm=="yan" else "-")
    ax.set(xlabel=r"$E_b/N_0$ (dB)",ylabel="Combined error (%)",xticks=[16,17,18,20])
    data = [r for r in decisions("repeatcheck") if r["db"]==18]
    bx.set_title("Missed reports at 18 dB",loc="left",fontsize=11)
    for j,(arm,label,color,_) in enumerate(styles):
        counts = np.zeros(2,int)
        for r in data:
            if r["arm"]!=arm:
                continue
            words = s.words(r["seed"],300,100)
            sizes = Counter(w>>85 for w in words)
            for w in set(words)-set(r["action"]):
                counts[int(sizes[w>>85]==1)]+=1
        x = np.arange(2)+(j-1.5)*.2
        bars = bx.bar(x,counts,width=.17,color=color)
        bx.bar_label(bars,fontsize=9,padding=3)
    bx.set(xticks=[0,1],xticklabels=["Shared placement","Single placement"],ylabel="Number missed")
    bx.set_ylim(0,bx.get_ylim()[1]*1.08)
    fig.legend(*ax.get_legend_handles_labels(),ncol=4,loc="upper left",bbox_to_anchor=(.02,.909))
    fig.text(.028,.046,"Groups use our 15-bit placement even for Yan. The parity-checked Yan adaptation receives activity and noise. Our receiver estimates both.",fontsize=8.8)
    fig.savefig(OUT/"repeats.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    with (OUT/"crossings.csv").open() as file:
        power(list(csv.DictReader(file)))
    with (OUT/"measurements.csv").open() as file:
        repeats(list(csv.DictReader(file)))
