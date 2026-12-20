"""One comparison figure from the paired decisions, including the published reference points."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from readout import OUT, paired, panel, rates

TEAL,GOLD,INK,PALE,GRAY = "#00786E","#C95317","#162E45","#DDE6EB","#576B80"
PANELS = [
    ("li16",18,[-8,-7.5,-7,-6,-4],[-9.5,-9,-8.5,-8,-7,-6,-4],"16 antennas","100 devices  /  3,200 uses"),
    ("li8",16,[-5.6,-4,-3.5,-3,-2,0],[-6.2,-5.9,-5.6,-5.3,-4.9],"8 antennas","100 devices  /  3,200 uses"),
    ("yan",24,[9.2,9.6,10,10.4,11.6,13.2],[8.8,9.2,9.6,10,10.4],"1 antenna","300 devices  /  30,000 uses"),
]


def chart():
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":GRAY,"xtick.color":GRAY,"ytick.color":GRAY})
    fig,axes = plt.subplots(1,3,figsize=(13,5.4))
    fig.subplots_adjust(top=.67,bottom=.24,left=.062,right=.98,wspace=.24)
    fig.text(.032,.923,"Energy needed under independent Rayleigh fading",weight="bold",fontsize=18)
    fig.text(.032,.856,"100 bits per device   /   Error is the missed fraction plus the false fraction among returns",color=GRAY,fontsize=11)
    for ax,(name,n,grid,own,title,sub) in zip(axes,PANELS):
        rows = panel(name,range(n),grid)
        local = rates(rows,"checked" if name=="yan" else "list_score").mean(0)[:,2]
        ref = rates(paired(name,range(n),own)).mean(0)[:,2]
        ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=25)
        ax.text(0,1.04,sub,transform=ax.transAxes,color=GRAY,fontsize=10)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color=PALE)
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.axhline(10,c=GRAY,lw=1,linestyle=(0,(3,3)))
        ax.plot(grid,100*local,"o-",color=GOLD,lw=2.2,ms=5)
        ax.plot(own,100*ref,"o-",color=TEAL,lw=2.2,ms=5)
        ax.yaxis.set_major_formatter(PercentFormatter(100,0))
        if name=="li16":
            ax.scatter([-8,-6,-4],[21.36,1.971,.251],marker="D",edgecolors=INK,facecolors="white",s=38,lw=1.7,zorder=4)
            ax.set(ylim=(-1,25),yticks=[0,5,10,15,20,25])
        if name=="li8":
            ax.set(ylim=(-1,max(45,100*max(local)+2)),yticks=[0,10,20,30,40])
        if name=="yan":
            ax.set(ylim=(0,16),yticks=[0,5,10,15],xticks=[9,10,11,12,13])
        ax.set_xlabel(r"Transmit $E_b/N_0$ (dB)",fontsize=10)
    fig.legend([Line2D([],[],c=c,marker="o",lw=2) for c in [TEAL,GOLD]]+
               [Line2D([],[],color=INK,marker="D",markerfacecolor="white",linestyle="none")],
               ["Our receiver","Local Li (left, centre) or Yan (right) adaptation","Li, published Fig. 6"],
               loc="lower left",bbox_to_anchor=(.024,.072),frameon=False,ncol=3,fontsize=10)
    fig.text(.032,.045,"18, 16 and 24 paired frames per point, respectively. Dashed line marks 10%. Yan publishes misses only, so that point is omitted.",color=GRAY,fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    chart()
