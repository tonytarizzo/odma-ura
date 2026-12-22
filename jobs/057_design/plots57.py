"""Paper comparisons and controlled ablations from the complete, paired Job 057 tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grid57 import PAPER
from study57 import job

NAMES = dict(pilot="Özates pilot",author="Özates GMAC",li="Li",yan="Yan",rule="054 rule",fixed="054 fixed",
             capped="First K",joint="053 joint",dec38="DEC-38 +24",retry="052",primary="Before retry",tin="TIN + list",
             signs="Sign only",reopen="Reopen",peel="Soft peeling",new="056",original="056",lp="Three levels",
             shared="Shared",ridge="Ridge",finite="Finite passes",limited="Capacity 200",limited_old="Old cap 200",
             even="0.65 split",split="0.45 split",strict="19-bit narrow",narrow="18-bit narrow",flat="Equal",
             strict_wide="19-bit wide",no_review="No revisit",no_fit="No fit",no_retry="No retry",pair="Pair + resume",
             scalar_base="Original",review="Revisit",pairs_only="Add pair",plain="List SIC",sc="SC + SIC",once="One fit",
             fit="Full fit",with_retry="Add retry",no_last="Add revisit",screen="Direct screen")
COLORS = ["#007969","#304e98","#c75616","#853c81","#a38102","#346e8b","#b73e55","#454e54","#809128"]
EB = r"Transmit $E_b/N_0$ (dB)"


def save(fig,folder,name):
    for ext in ("pdf","png"):
        fig.savefig(folder/(name+"."+ext),dpi=165,bbox_inches="tight")
    plt.close(fig)


def panel(ax,title):
    ax.set_title(title,loc="left",fontsize=11,weight="bold")
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)


def curve(ax,arm,x,y,j):
    ax.plot(x,y,color=COLORS[j],marker="os^DvP>Xh"[j],ms=4,lw=1.65,ls="-" if j<4 else "--",label=NAMES[arm])


def draw(folder,nodes,thresholds,pairs):
    from report57 import LADDERS
    def required(name,title,items):
        cols = 2 if len(items)<=4 else 3
        fig,axes = plt.subplots(len(items)//cols,cols,figsize=(cols*5,4.1*(len(items)//cols)),squeeze=False,layout="constrained")
        fig.suptitle(title,weight="bold")
        for ax,(prefix,test,label,arms) in zip(axes.flat,items):
            panel(ax,label)
            for j,arm in enumerate(arms.split()):
                rows = sorted((r for r in thresholds if r["panel"].startswith(prefix) and r["test"]==test and
                               r["arm"]==arm and r["k"]>=10 and not r["panel"].startswith("steps")),key=lambda r:r["k"])
                if not rows:
                    continue
                curve(ax,arm,[r["k"] for r in rows],[r["db"] for r in rows],j)
                for r in rows:
                    if r["status"]!="bracketed":
                        high = r["status"]!="below"
                        ax.scatter([r["k"]],[.98-j*.023 if high else .02+j*.023],transform=ax.get_xaxis_transform(),
                                   color=COLORS[j],marker="x" if high else "v",s=19)
            if prefix=="m8k" and test=="sum10":
                ax.scatter(*zip(*job.compare.MARKERS.items()),marker="+",color="black",label="Özates figure")
            if test=="miss05":
                ax.scatter(list(PAPER),[p[-1] for p in PAPER.values()],marker="+",color="black",label="Özates figure")
            ax.set(xlabel="Active devices",ylabel="Required "+EB,xlim=(0,335))
            ax.legend(fontsize=8,frameon=False,ncol=2)
        fig.supxlabel("× at top    target missed at last sample       ▾ at bottom    met at first sample and thereafter",size=9)
        save(fig,folder,name)

    main = "joint retry dec38 author capped"
    required("gaussian","100 bits  /  30,000 real uses  /  one antenna, unit gain",[
        ("g","miss05","5% membership misses",main),("g","service","5% missed copies and 2% false",main),
        ("g","sum10","10% combined, including transfers",main+" yan li"),
        ("g","sum02","2% combined, including transfers",main+" yan li")])
    required("scalar","One independent Rayleigh channel  /  30,000 complex uses",[
        ("s",f"sum{v:02d}",f"{v}% combined","pair scalar_base yan pilot li") for v in (10,2)])
    for v in (10,2):
        series = {4:"split finite",8:"new strict finite",12:"new",16:"new",50:"shared"}
        items = [(f"m{m}k",f"sum{v:02d}",f"{m} antennas",a+" pilot li") for m,a in series.items()]
        items.append(("m8k",f"sum{v:02d}","Eight-antenna power policies","new strict finite rule lp"))
        required(f"array{v}",f"{v}% combined error  /  100 bits, 3,200 complex uses",items)
        items = [(tag+"k",f"sum{v:02d}",label,("new finite limited" if tag=="b128" else "new")+" rule fixed pilot li")
                 for tag,label in zip(("b64","b128","n4000","n6400"),("64 bits","128 bits","4,000 uses","6,400 uses"))]
        required(f"services{v}",f"Eight antennas  /  {v}% combined  /  one change from 100 bits and 3,200 uses",items)
    required("design","Effect of changing the installed design",[
        ("m4k","sum10","Four antennas, 10%","split finite original limited_old limited"),
        ("m4k","sum02","Four antennas, 2%","split finite original limited_old limited"),
        ("m50k","sum05","50 antennas, 5%","shared ridge rule pilot li"),
        ("b128k","sum10","128 bits, 10%","new finite even limited")])

    def energy(name,title,items):
        fig,axes = plt.subplots((len(items)+1)//2,2,figsize=(11,4*((len(items)+1)//2)),layout="constrained")
        fig.suptitle(title,weight="bold")
        for ax,(which,metric,label,arms) in zip(axes.flat,items):
            panel(ax,label)
            for j,arm in enumerate(arms):
                data = sorted((r["db"],r[metric]) for r in nodes if r["panel"]==which and r["arm"]==arm and metric in r)
                if data:
                    x,y = zip(*data)
                    curve(ax,arm,x,np.array(y)*(100 if metric in ("combined","miss","false","severe","weak","strong") else 1),j)
            if metric in ("combined","miss","false","severe","weak","strong"):
                if metric=="combined":
                    for goal in (2,10):
                        ax.axhline(goal,ls=":",lw=.9,color="#505866")
                ax.set_yscale("symlog",linthresh=1)
                ticks = [0,.25,1,2,5,10,25,50,100]
                ax.set_yticks(ticks,[str(y) for y in ticks])
                ax.set_ylabel(metric.capitalize()+" (%)")
            else:
                ax.set_ylabel({"opening":"Accepted in first pass","seconds":"Seconds / frame","activity_mae":"Activity MAE",
                               "noise_mae":"Mean absolute relative error"}[metric])
            ax.set_xlabel(EB)
            ax.legend(fontsize=8,ncol=2,frameon=False)
        save(fig,folder,name)

    energy("stages","Cumulative decoding stages  /  fixed messages and noise within each panel",[
        (p,"combined",title,LADDERS.get(p,LADDERS["scalar"])) for p,title in
        (("g250","GMAC, 250 devices"),("s300","Scalar Rayleigh, 300"),("steps8","Eight antennas, 320"),("steps50","50 antennas, 300"))])
    power = ("new","flat","narrow","strict_wide","strict")
    energy("ablation","Eight antennas  /  320 devices",[
        ("steps8","combined","Remove a single stage",("new","no_fit","no_retry","no_review","no_last")),
        ("steps8","combined","Vary powers and check policy",power),
        ("steps8","miss","Missed reports",power),("steps8","false","False fraction",power)])
    energy("powers","Eight antennas  /  320 devices  /  matched placement labels",[
        ("steps8",key,title,(*power,"finite")) for key,title in (("weak","Misses in lowest placement third"),
        ("strong","Misses in highest placement third"),("opening","First-pass acceptances"),("severe","At least half missed"))])
    energy("diagnostics","How cancellation starts and where it stalls",[
        (p,key,title,arms) for p,title,arms in (("steps8","Eight antennas",("plain","new","flat","strict")),
                ("b128k320","128 bits",("new","even","finite"))) for key in ("opening","severe")])
    energy("cost","Measured seconds per frame  /  direct evaluations only",[
        (p,"seconds",label,arms) for p,label,arms in (("g250","GMAC",("joint","retry","dec38","author")),
            ("s300","Scalar Rayleigh",("pair","pilot","li","yan")),("m8k320","Eight antennas",("finite","strict","pilot","li")),
            ("m50k300","50 antennas",("ridge","shared","pilot","li")))])
    energy("meters","Blind estimation  /  absolute deviations from simulated truth",[
        (p,key,title,arms) for p,title,arms in (("g250","GMAC, 250",("joint",)),("steps8","Eight antennas, 320",("new","strict","finite")))
        for key in ("activity_mae","noise_mae")])
    fig,axes = plt.subplots(2,2,figsize=(11,8),layout="constrained")
    fig.suptitle("Incremental saving in required energy  /  positive favours the addition",weight="bold")
    for ax,name,test in zip(axes.flat,("g250","s300","steps8","steps50"),("service","sum02","sum10","sum05")):
        stages = LADDERS.get(name,LADDERS["scalar"])
        panel(ax,dict(g250="GMAC 5% / 2%",s300="Scalar 2%",steps8="Eight antennas 10%",steps50="50 antennas 5%")[name])
        rows = [next(r for r in pairs if (r["panel"],r["test"],r["control"],r["candidate"])==(name,test,a,b))
                for a,b in zip(stages,stages[1:])]
        ax.axvline(0,color="0.7",lw=1)
        for j,r in enumerate(rows):
            if np.isfinite(r["saving"]):
                ax.scatter(r["saving"],j,color=COLORS[0])
                if np.isfinite([r["low"],r["high"]]).all():
                    ax.plot([r["low"],r["high"]],[j,j],color=COLORS[0])
                else:
                    ax.annotate("open interval",(r["saving"],j),xytext=(4,5),textcoords="offset points",fontsize=8)
            else:
                ax.text(.05,j,"unbracketed",size=8,va="center",transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(rows)),[NAMES[r["candidate"]] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel("Saving over preceding stage (dB)")
    save(fig,folder,"increments")
