"""Figures for the paired Job 058 tables. Each curve or bar group holds the public waveform fixed."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

import grid58 as g
import grid57
from analysis58 import cluster58, read

INK,NOTE,GRID = "#132F42","#495F70","#DCE6EA"
TEAL,BLUE,RED,GOLD,GREY = "#007567","#3458AC","#B64C20","#926509","#697C8E"
EB = r"Required $E_b/N_0$ (dB)"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":INK,"axes.labelcolor":NOTE,"axes.labelsize":10,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                     "legend.frameon":False,"legend.fontsize":9.3,"legend.handlelength":1.7,"legend.labelspacing":.43,
                     "xtick.color":NOTE,"ytick.color":NOTE,"xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})


def title(ax,heading,unit):
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.7,color=GRID)
    ax.text(0,1.16,heading,transform=ax.transAxes,size=12.5,weight="bold")
    ax.text(0,1.045,unit,transform=ax.transAxes,size=10,color=NOTE)


def line(ax,x,y,label,col,marker="o",ls="-"):
    ax.plot(x,y,label=label,color=col,marker=marker,lw=2,ms=6.6,mec="white",mew=.8,ls=ls,clip_on=False)


def bars(ax,labels,series,decimals=2):
    x = np.arange(len(labels))
    width = .79/len(series)
    for i,(name,color,y) in enumerate(series):
        z = x+(i-(len(series)-1)/2)*width
        ax.bar(z,y,width=width*.89,color=color,label=name)
        for pos,value in zip(z,y):
            ax.annotate(f"{value:.{decimals}f}",(pos,value),xytext=(0,4),textcoords="offset points",
                        color=color,ha="center",size=9.1,weight="bold")
    ax.set_xticks(x,labels)
    ax.legend(loc="upper left",ncols=len(series),columnspacing=1.1,handlelength=1.1,borderpad=.1)


def charts(db,axes):
    left,right = axes
    title(left,"One antenna, no fading","100 bits in 30,000 real uses   /   5% missed messages")
    for arm,ks,label,col,marker,ls in [
        ("joint",[50,100,150,200,225,250,275,300,320],"256 signs, full spread",GREY,"o","--"),
        ("author",[50,100,150,200,250,300],"Local Özates",GOLD,"s","-."),
        ("resumed",[50,100,150,200],"512 signs, adaptive",TEAL,"o","-")]:
        line(left,ks,[db[f"g{k}",arm,"miss05"] for k in ks],label,col,marker,ls)
    left.scatter(list(grid57.PAPER),[r[-1] for r in grid57.PAPER.values()],marker="x",s=46,lw=1.9,c=RED,zorder=5,label="Published (approx.)")
    left.set(xlabel="Active devices",ylabel=EB,xlim=(38,332),ylim=(-.12,4.55),xticks=[50,100,150,200,250,300,320])
    left.legend(loc="upper left",borderpad=.15)
    title(right,"Changing only the packet energies","256 signs and the same receiver   /   5% missed messages")
    ks = [150,200,250]
    bars(right,ks,[(n,c,[db[f"g{k}",arm,"miss05"] for k in ks]) for arm,n,c in
                   [("equal053","Equal",TEAL),("half053","Half spread",BLUE),("joint","Full spread",GREY)]])
    right.set(xlabel="Active devices",ylabel=EB,ylim=(0,3.85),yticks=[0,1,2,3])


def chart_array(ax,db,t):
    ks = grid57.LOADS
    title(ax,"Eight antennas at "+("10%" if t=="sum10" else "2%")+" combined error","100 bits in 3,200 complex uses   /   independent Rayleigh fading")
    for arm,label,col,m,ls in [("new","Wide, 18-bit",RED,"s","--"),("strict","Narrow, 19-bit",GREY,"^",":"),
                               ("flat","Equal, 18-bit",TEAL,"o","-")]:
        line(ax,ks,[db[f"m8k{k}",arm,t] for k in ks],label,col,m,ls)
    for arm,xs,c in [("adapt_flat",[100,200,320],TEAL),("adapt_wide",[320],RED)]:
        ax.scatter(xs,[db[f"m8k{k}",arm,t] for k in xs],marker="D",s=64,facecolor="white",edgecolor=c,lw=2,zorder=5)
    ax.scatter([],[],marker="D",s=39,facecolor="white",edgecolor=INK,lw=1.7,label="Adaptive")
    ax.set(xlabel="Active devices",ylabel=EB,xticks=ks,xlim=(1,330),ylim=(-6.53,-4.25) if t=="sum10" else (-4.96,-3.16))
    ax.legend(loc="upper left",ncols=2,columnspacing=1.2,borderpad=.12)


def other(axes,db,nodes):
    left,right = axes
    title(left,"Four antennas at 10% combined error","Power choices for a service supporting up to 320 devices")
    ks = [100,200,320]
    for arm,label,col,m,ls in [("guard","Asymmetric split",GREY,"^","--"),("split","0.45 / 1.55",BLUE,"s","-."),
                               ("adapt_split","0.45 / 1.55 + adaptive",TEAL,"o","-")]:
        line(left,ks,[db[f"m4k{k}",arm,"sum10"] for k in ks],label,col,m,ls)
    left.set(xlabel="Active devices",ylabel=EB,xlim=(90,330),xticks=ks,ylim=(-.25,3.25))
    left.legend(loc="upper left")
    title(right,"One fading antenna, 10 devices","64 new frames   /   identical verification budget")
    for arm,n,c,m,ls in [("original","Original",GREY,"s","--"),("early","Refit after 64 placements",TEAL,"o","-")]:
        xy = sorted((float(r["db"]),100*float(r["combined"])) for r in nodes if r["panel"]=="s10check" and r["arm"]==arm)
        line(right,*zip(*xy),n,c,m,ls)
    right.axhline(2,color=RED,lw=1.1,ls=(0,(2,3)),label="2% target")
    right.yaxis.set_major_formatter(PercentFormatter(100,0))
    right.set(xlabel=r"Transmit $E_b/N_0$ (dB)",ylabel="Combined error",ylim=(0,12),xticks=[9,11,15,17,20,23])
    right.legend(loc="upper right")


def transfer(folder):
    rows = read(folder/"transfer.csv")
    labels = {"m4":"4 antennas","m12":"12 antennas","m16":"16 antennas","m50":"50 antennas",
              "b64":"64 bits","b128":"128 bits","n4000":"4,000 uses","n6400":"6,400 uses"}
    fig,axes = plt.subplots(1,2,figsize=(11.6,5.6),sharey=True)
    fig.subplots_adjust(left=.132,right=.976,bottom=.22,top=.73,wspace=.13)
    fig.text(.03,.91,"What does a higher capacity commitment cost?",weight="bold",fontsize=18)
    fig.text(.03,.85,"Energy saved against the fixed reference (dB)   /   green uses less energy, brown uses more",color=NOTE)
    for ax,cap in zip(axes,(320,200)):
        table = {(r["panel"],r["test"]):float(r[f"revised{cap}"]) for r in rows}
        cells = np.array([[table[f"{p}k{k}",t] for t in ("sum10","sum02") for k in (100,200)] for p in labels])
        ax.imshow(cells,aspect="auto",cmap="BrBG",vmin=-2,vmax=2)
        for (i,j),value in np.ndenumerate(cells):
            ax.text(j,i,f"{value:+.2f}",ha="center",va="center",color="white" if abs(value)>1.24 else INK)
        ax.axvline(1.5,color="white",lw=2)
        ax.set_title(f"Designed for up to {cap} devices",loc="left",size=12.6,weight="bold",color=INK,pad=12)
        ax.set_xticks(range(4),["100 active\n10% error","200 active\n10% error","100 active\n2% error","200 active\n2% error"])
        ax.set_yticks(range(8),list(labels.values()))
    fig.text(.03,.056,"Only the 4-antenna and 128-bit designs changed with capacity. The other six rows reuse the original transfer tests.",color=NOTE)
    fig.text(.03,.021,"These are measured point estimates for the suggested designs, before adaptive search. Each row changes one system input.",color=NOTE)
    fig.savefig(folder/"transfer.png",dpi=155)
    plt.close(fig)


def main(folder):
    transfer(folder)
    db = {(r["panel"],r["arm"],r["test"]):float(r["db"]) for src in (grid57.OUT/g.PRIOR/"analysis",folder)
          for r in read(src/"thresholds.csv") if r["status"]=="bracketed"}
    nodes = read(folder/"nodes.csv")
    for name,heading,sub in [
        ("overview","What changes when the receiver can adapt?","Transmit energy per bit   /   lower is better   /   each design is fixed before traffic arrives"),
        ("power","Power allocation depends on the reliability target","The same eight-antenna transmitter and receiver settings are used along each line")]:
        fig,axes = plt.subplots(2,2,figsize=(12.7,8.55))
        fig.subplots_adjust(left=.076,bottom=.140,right=.98,top=.822,wspace=.245,hspace=.65)
        fig.text(.028,.944,heading,size=18.7,weight="bold")
        fig.text(.028,.903,sub,color=NOTE,size=11)
        if name=="overview":
            charts(db,axes[0])
            other(axes[1],db,nodes)
            text = ("Top   16–32 frames per load. The full-spread curve includes earlier results. The local paper receiver knows activity and noise.",
                    "Bottom   Combined error adds missed reports and false returns as fractions of the transmitted and returned lists, respectively.")
        else:
            for ax,t in zip(axes[0],("sum10","sum02")):
                chart_array(ax,db,t)
            left,right = axes[1]
            title(left,"Eight antennas, 320 devices","Combined error around the 10% target   /   32 paired frames")
            for arm,n,c,m,ls in [("flat","Equal",GREY,"o","--"),("adapt_flat","Equal + adaptive",TEAL,"o","-"),
                                 ("new","Wide",GOLD,"s",":"),("adapt_wide","Wide + adaptive",RED,"s","-")]:
                xy = sorted((float(r["db"]),100*float(r["combined"])) for r in nodes
                            if r["panel"]=="m8k320" and r["arm"]==arm and -5.15<=float(r["db"])<=-4.4)
                line(left,*zip(*xy),n,c,m,ls)
            left.axhline(10,color=INK,lw=1.1,ls=(0,(2,3)))
            left.yaxis.set_major_formatter(PercentFormatter(100,0))
            left.set(xlabel=r"Transmit $E_b/N_0$ (dB)",ylabel="Combined error",ylim=(0,69),xticks=[-5.1,-4.95,-4.8,-4.65,-4.5,-4.4])
            left.legend(loc="upper right")
            title(right,"Who pays for the stronger packets?","Missed messages at −3.60 dB   /   adaptive search, 320 devices")
            strata = read(folder/"power_groups.csv")
            def rates(arm):
                rows = [r for r in strata if r["arm"]==arm and float(r["db"])==-3.6]
                def group(key,j):
                    return sum(int(r[key]) for r in rows if int(r["group"])==j)
                return [100*group("missed",j)/group("assigned",j) for j in range(1,5)]
            bars(right,["0.77","0.83","0.97","1.33"],[("Equal",TEAL,rates("adapt_flat")),("Wide",RED,rates("adapt_wide"))])
            right.set(ylabel="Missed messages",xlabel="Energy assigned under wide powers",ylim=(0,3.95))
            right.yaxis.set_major_formatter(PercentFormatter(100,0))
            text = ("Top   Diamonds show separate adaptive tests at measured loads only. Lines use the earlier receiver. Each load uses 12–32 frames.",
                    "Bottom   The right panel follows the same messages under both allocations. At equal power each message has energy one.")
        for y,s in zip((.052,.023),text):
            fig.text(.028,y,s,size=9.4,color=NOTE)
        for suffix in ("pdf","png"):
            fig.savefig(folder/f"{name}.{suffix}",dpi=146)
        plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10.6,3.85))
    fig.subplots_adjust(left=.079,right=.987,top=.81,bottom=.17,wspace=.28)
    charts(db,axes)
    axes[0].set_xticks([50,100,150,200,250,320])
    fig.savefig(folder/"traffic.pdf")
    plt.close(fig)


if __name__=="__main__":
    main(g.OUT/"cluster"/cluster58.release()/"analysis")
