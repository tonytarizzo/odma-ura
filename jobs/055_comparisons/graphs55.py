"""Curves, threshold brackets and failure diagnostics for the completed 055 sweep."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import study55 as st
from compare import MARKERS

INK = "#182f40"
LABEL = dict(rule="Our design rule",fixed="Our fixed design",pilot="Local Özates",li="Local Li",yan="Yan adaptation",gmac="Our GMAC")
COLOR = dict(rule="#007566",fixed="#4258aa",pilot="#93569a",li="#c35b10",yan="#83622c",gmac="#007566")
STYLE = dict(rule="o-",fixed="s--",pilot="D-",li="^-",yan="v-",gmac="o-")
PUB = "#263645"


def canvas(title,subtitle,rows,cols,arms,published=False):
    fig,axes = plt.subplots(rows,cols,figsize=(13,5.5 if rows==1 else 8),squeeze=False)
    top = .74 if rows==1 else .81
    fig.subplots_adjust(top=top,left=.075,right=.975,bottom=.17 if rows==1 else .12,wspace=.25,hspace=.48)
    fig.text(.04,.955,title,size=16,color=INK,weight="bold",va="top")
    fig.text(.04,.955-(1-top)*.27,subtitle,size=10,color="#536675",va="top")
    handles = [Line2D([],[],marker=STYLE[a][0],ls=STYLE[a][1:],color=COLOR[a],label=LABEL[a],ms=5) for a in arms]
    if published:
        handles.append(Line2D([],[],marker="x",ls="",color=PUB,label="Published (approx.)"))
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.031,top+.037),ncol=len(handles),frameon=False,fontsize=9)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce6e8")
        ax.tick_params(length=0,pad=5,labelsize=9)
    return fig,axes


def finish(fig,path,note):
    fig.text(.04,.025,note,color="#455d6c",size=9)
    fig.savefig(path,dpi=165)
    plt.close(fig)


def title(ax,text):
    ax.set_title(text,loc="left",fontsize=11,weight="bold",color=INK,pad=9)


def curve(ax,x,y,arm):
    ax.plot(x,y,STYLE[arm],lw=1.6,ms=4,color=COLOR[arm],clip_on=False)


def thresholds_plot(ax,table,names,x,arms,target,relative=False):
    # A failed search has no numerical crossing. Mark it outside the axis, never as an artificial penalty.
    values = {}
    for name in names:
        for arm in arms:
            key = "rule" if name.startswith("load") and arm=="fixed" else arm
            values[name,arm] = table[name,key,target]
    best = {n:min((r["db"] for (name,_),r in values.items() if name==n and r["db"] is not None),default=0) for n in names}
    for j,arm in enumerate(arms):
        y = []
        for name,at in zip(names,x):
            r = values[name,arm]
            if r["db"] is None:
                y.append(np.nan)
                below = r["status"]=="below grid"
                ax.scatter(at,.035+j*.036 if below else .965-j*.036,s=35,c=COLOR[arm],marker="v" if below else "x",
                           transform=ax.get_xaxis_transform(),clip_on=False,zorder=5)
            else:
                y.append(r["db"]-(best[name] if relative else 0.))
                if not relative:
                    ax.vlines(at,r["left"],r["right"],color=COLOR[arm],alpha=.5,lw=1)
        curve(ax,x,y,arm)
    ax.margins(x=.065,y=.20)
    ax.set_xticks(x)


def error_plot(ax,nodes,panel,arms):
    for arm in arms:
        rows = [r for r in nodes if r["panel"]==panel and r["arm"]==arm]
        if rows:
            curve(ax,[r["db"] for r in rows],[100*r["combined"] for r in rows],arm)
    for target in (2,10):
        ax.axhline(target,color="#879398",ls=":",lw=1)
    ax.set_yscale("symlog",linthresh=1)
    ticks = [0,1,2,5,10,20,50,100,200]
    ax.set_yticks(ticks,labels=ticks)
    ax.set_ylim(-.05,210)
    ax.set_xlabel("Transmit $E_b/N_0$ (dB)")


def preview(dest,nodes):
    arms = ["rule","pilot","li"]
    fig,axes = canvas("Light traffic on eight independent Rayleigh antennas",
                      "100 bits   /   3,200 complex uses   /   First two panels from Job 055, third from the earlier paired checks.",
                      1,3,arms,True)
    for ax,k in zip(axes[0],(10,50,100)):
        name = f"load{k}"
        count = next(r["frames"] for r in nodes if r["panel"]==name)
        title(ax,f"{k} active devices   /   {count} frames")
        error_plot(ax,nodes,name,arms)
        ax.set_ylim(-.04,105)
    axes[0,2].scatter([-5.3],[10],marker="x",s=52,c=PUB,zorder=7)
    axes[0,0].set_ylabel("Missed plus false (%)")
    finish(fig,dest/"light.png","Dotted lines mark 2% and 10%. Lower and further left is better. Our fixed and rule-based settings agree here. The published point is from Özates et al.")


def savings(dest,table):
    cases = [("m4","4 antennas"),("m12","12 antennas"),("m16","16 antennas"),("m50","50 antennas"),
             ("n4000","4,000 uses"),("n6400","6,400 uses"),("b64","64 bits"),("b128","128 bits")]
    columns = [(.1,100),(.1,200),(.02,100),(.02,200)]
    pairs = [("rule","fixed","Calculated vs fixed"),("rule","pilot","Calculated vs pilot"),("fixed","pilot","Fixed vs pilot")]
    fig,axes = plt.subplots(1,3,figsize=(12.6,5.35))
    fig.subplots_adjust(left=.13,right=.98,bottom=.125,top=.675,wspace=.12)
    fig.text(.03,.922,"How much transmit energy does each design save?",weight="bold",size=16,color=INK)
    fig.text(.03,.863,"Change one input from 8 antennas, 3,200 complex uses and 100 bits. Each column gives the combined error target and active load.",
             color="#42596b",size=10)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("gain",["#a83d24","#f5f6f7","#006c63"])
    for ax,(arm,ref,heading) in zip(axes,pairs):
        values = np.full((len(cases),len(columns)),np.nan)
        for i,(name,_) in enumerate(cases):
            for j,(target,k) in enumerate(columns):
                panel = name+(f"k{k}" if k==100 or name.startswith("m") else "")
                a,b = (table[panel,m,target]["db"] for m in (arm,ref))
                if a is not None and b is not None:
                    values[i,j] = b-a
        ax.imshow(values,cmap=cmap,vmin=-1.2,vmax=1.2,aspect="auto")
        ax.set_title(heading,weight="bold",color=INK,fontsize=12,pad=10)
        ax.set_xticks(range(4),[f"{t:.0%}\n{k}" for t,k in columns])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(cases)),[name for _,name in cases] if ax==axes[0] else [])
        ax.tick_params(length=0,pad=6,colors=INK,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.axvline(1.5,color="white",lw=3)
        for y in (3.5,5.5):
            ax.axhline(y,color="white",lw=3)
        for (i,j),v in np.ndenumerate(values):
            label = f"{v:+.2f}".replace("-","−") if np.isfinite(v) else "—"
            if abs(v)<.005:
                label = "0.00"
            ax.text(j,i,label,ha="center",va="center",size=10,color="white" if abs(v)>.76 else INK)
    finish(fig,dest/"savings.png","Positive values favour the first design. All differences are in dB. Shading saturates at ±1.2 dB. The pilot is our local Özates reconstruction.")


def figures(dest,nodes,thresholds):
    table = {(r["panel"],r["arm"],r["target"]):r for r in thresholds}
    savings(dest,table)
    loads = [p.k for p in st.panels() if p.key==st.ANCHOR]
    names = [f"load{k}" for k in loads]
    arms = ["rule","pilot","li"]
    note = "Cross at top = target missed at highest tested energy. Triangle below = already met at lowest. Gaps are not interpolated."
    fig,axes = canvas("Eight antennas across the full load range",
                      "100 bits   /   3,200 complex uses   /   Fixed and calculated designs coincide here. Vertical bars show sampled brackets.",
                      1,2,arms,True)
    for ax,target in zip(axes[0],(.1,.02)):
        title(ax,f"{target:.0%} combined error")
        thresholds_plot(ax,table,names,loads,arms,target)
        if target==.1:
            ax.scatter(*zip(*MARKERS.items()),marker="x",s=42,color=PUB,zorder=7)
        ax.set_xlabel("Active devices")
    axes[0,0].set_ylabel("Required transmit $E_b/N_0$ (dB)")
    li = table["load100","li",.02]
    if li["db"] is not None and any(r["panel"]=="load100" and r["arm"]=="li" and r["db"]<li["left"]
                                   and r["combined"]<=.02 for r in nodes):
        axes[0,1].annotate("Li at 100 devices crossed 2% more than once.\nThe marker shows the last crossing.",
                           (100,li["db"]),xytext=(16,0),textcoords="offset points",va="center",fontsize=8.5,color=INK)
    finish(fig,dest/"page7.png","Dark crosses show approximate published Özates values at 10%. Orange crosses flag loads where Li missed the target through +12 dB.")

    arms = ["fixed","rule","pilot","li"]
    for target,relative in [(.10,False),(.02,False),(.10,True),(.02,True)]:
        heading = "Penalty against the best measured crossing" if relative else "Transfer"
        note2 = ("At each setting, subtract the lowest bracketed energy from each method. Only bracketed results can win."
                 if relative else "Change one input at a time around 100 bits, 3,200 uses, eight antennas. Vertical bars are sampled energy brackets.")
        fig,axes = canvas(f"{heading} at {target:.0%} combined error",note2,2,3,arms)
        for row,k in enumerate([100,200]):
            suffix = "k100" if k==100 else ""
            cases = [("Receive antennas",[4,8,12,16,50],[f"m4k{k}",f"load{k}",f"m12k{k}",f"m16k{k}",f"m50k{k}"]),
                     ("Complex uses",[3200,4000,6400],[f"load{k}","n4000"+suffix,"n6400"+suffix]),
                     ("Payload bits",[64,100,128],["b64"+suffix,f"load{k}","b128"+suffix])]
            for ax,(label,x,ns) in zip(axes[row],cases):
                title(ax,f"{label}   /   {k} active")
                if len(x)==5:
                    ax.set_xscale("log")
                thresholds_plot(ax,table,ns,x,arms,target,relative)
                ax.set_xticks(x,labels=x)
            axes[row,0].set_ylabel("Excess energy (dB)" if relative else "Required $E_b/N_0$ (dB)")
        plot = "penalty" if relative else "transfer"
        finish(fig,dest/f"{plot}{int(target*100)}.png",note)

    fig,axes = canvas("Where does recovery break down?",
                      "Eight antennas, 3,200 uses. Each point uses the lowest tested combined error for that method and load.",
                      1,3,["rule","pilot","li"])
    for ax,header in zip(axes[0],["Lowest observed error (%)","First pass recovered (%)","Li discovery and selection (%)"]):
        title(ax,header)
        ax.set_xlabel("Active devices")
        ax.set_xticks(loads)
    for arm in ("rule","pilot","li"):
        rows = [min((r for r in nodes if r["panel"]==n and r["arm"]==arm),key=lambda r:r["combined"]) for n in names]
        curve(axes[0,0],loads,[100*r["combined"] for r in rows],arm)
        if arm!="li":
            curve(axes[0,1],loads,[100*r["first"]/r["k"] for r in rows],arm)
        else:
            for key,fmt,label in [("detected","o-","Pilot"),("kept","s--","Correct pair in ten"),("selected","^-","Final pair")]:
                axes[0,2].plot(loads,[100*r[key]/r["k"] for r in rows],fmt,label=label,ms=4)
            axes[0,2].legend(fontsize=8,frameon=False)
    for ax in axes[0]:
        ax.set_ylim(-3,max(105,ax.get_ylim()[1]))
    finish(fig,dest/"failures.png","Best observed errors are diagnostic. The energy grids differ. Li uses parallel updates, so a first cancellation pass does not apply.")

    unit(dest,nodes)
    single(dest,nodes,table,arms)


def unit(dest,nodes):
    fig,axes = plt.subplots(1,3,figsize=(12,4.6),sharey=True)
    fig.subplots_adjust(left=.225,right=.965,top=.72,bottom=.18,wspace=.25)
    fig.text(.04,.9,"Where Li loses messages on a real unit-gain channel",color=INK,size=16,weight="bold")
    fig.text(.04,.83,"3 dB   /   30,000 real uses   /   Six paired frames per load   /   Labels give mean messages per frame.",color="#526775")
    labels = ["Pilot identified","Pair in top ten","Pair selected","Message decoded","Top ten with perfect pilots"]
    for ax,k in zip(axes,(10,100,300)):
        title(ax,f"{k} active devices")
        r, = [r for r in nodes if r["panel"]==f"unit{k}" and r["arm"]=="li" and r["db"]==3]
        counts = [r["detected"],r["kept"],r["selected"],k*(1-r["miss"]),r["eligible"]]
        share = 100*np.array(counts)/k
        ax.barh(range(5),share,height=.55,color=["#617485","#c9692b","#aa4d18",COLOR["rule"],COLOR["fixed"]])
        for j,(n,v) in enumerate(zip(counts,share)):
            ax.text(v+2,j,f"{n:.1f}".removesuffix(".0"),va="center",color=INK,size=10)
        ax.axhline(3.5,lw=1.,color="#dbe4ea")
        ax.set(yticks=range(5),yticklabels=labels,xlim=(0,118),ylim=(4.6,-.6),xticks=[0,50,100])
        ax.set_xlabel("Share of sent messages (%)",fontsize=9)
        ax.grid(axis="x",color="#dbe4ea")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.04,.04,"The final row gives an upper bound from the observed shortlist, even if every pilot were found. Only the first four rows describe actual decoding.",color="#455d6c",size=9)
    fig.savefig(dest/"unit.png",dpi=165)
    plt.close(fig)


def single(dest,nodes,table,arms):
    ks = [100,200,300]
    names = [f"single{k}" for k in ks]
    fig,axes = canvas("Five receivers on a single Rayleigh antenna",
                      "100 bits   /   30,000 complex uses   /   Every method is scored on misses plus false returns.",
                      1,3,arms+["yan"])
    for ax,target in zip(axes[0],(.10,.02)):
        title(ax,f"Required energy (dB) at {target:.0%}")
        thresholds_plot(ax,table,names,ks,arms+["yan"],target)
    title(axes[0,2],"Lowest observed error (%)")
    for a in arms+["yan"]:
        curve(axes[0,2],ks,[100*table[n,a,.1]["best_error"] for n in names],a)
    for ax in axes[0]:
        ax.set_xlabel("Active devices")
        ax.set_xticks(ks)
    finish(fig,dest/"single.png","Cross at top = missed at highest tested energy. Triangle below = already met at lowest. The pilot and Li receivers are transfers to this channel.")

    fig,axes = canvas("Single-antenna transfers","Left and middle use 30,000 complex Rayleigh samples. Right uses 30,000 real unit-gain samples and our GMAC receiver.",
                      1,3,arms+["yan","gmac"])
    for ax,name,k in zip(axes[0],["single100","single300","unit300"],[100,300,300]):
        title(ax,("Unit gain" if name=="unit300" else "Rayleigh")+f"   /   {k} active")
        error_plot(ax,nodes,name,arms+["yan","gmac"])
    axes[0,0].set_ylabel("Combined error (%)")
    finish(fig,dest/"scalar.png","Dotted lines mark 2% and 10%. The vertical scale expands small errors. Yan uses parity-valid returns here. All scalar transfers are local adaptations.")

    fig,axes = canvas("Energy and error on matched frames",
                      "100 devices at 16 antennas and eight antennas, then 300 devices on one Rayleigh antenna. Published markers use their own criteria.",
                      1,3,arms+["yan"],True)
    for ax,name,header in zip(axes[0],["m16k100","load100","single300"],["16 antennas   /   3,200 uses","8 antennas   /   3,200 uses","1 antenna   /   30,000 uses"]):
        title(ax,header)
        error_plot(ax,nodes,name,arms+["yan"])
    axes[0,0].scatter([-8,-6,-4],[21.36,1.971,.251],marker="x",s=48,color=PUB,zorder=7)
    axes[0,1].scatter([-5.3],[10],marker="x",s=48,color=PUB,zorder=7)
    axes[0,0].set_ylabel("Combined error (%)")
    finish(fig,dest/"energy.png","Published Li and Özates markers only. Yan reports misses alone, so its published point is excluded. Dotted lines mark 2% and 10%.")
