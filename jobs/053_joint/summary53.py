"""Load curves for complete, paired holdouts. Mark one-sided grid limits explicitly."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from curve_stats import COLUMNS, audit, compare, interval, means, resample


def endpoint(q):
    lo,point,hi = q
    if np.isneginf(point):
        return "at_most",hi
    if np.isposinf(point):
        return "above",lo
    return "bracketed",point


def plot(path,rows,labels,paper):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,2,figsize=(12.5,5.6),sharey=True)
    fig.subplots_adjust(bottom=.26,top=.84,wspace=.08,left=.07,right=.98)
    colors = ("#6a7180","#ae592f","#4367aa","#05796c")
    for ax,metric,title in zip(axes,("membership","service"),("5% membership misses","5% missed copies and 2% false returns")):
        for (arm,label),color in zip(labels.items(),colors):
            data = [r for r in rows if r["metric"]==metric and r["arm"]==arm]
            x = [r["users"] for r in data]
            y = [r["dB"] if r["status"]=="bracketed" else np.nan for r in data]
            ax.plot(x,y,"o-",label=label,color=color,ms=4,lw=1.85)
            for r in data:
                if r["status"]=="bracketed":
                    ax.vlines(r["users"],r["left_dB"],r["right_dB"],color=color,alpha=.65)
                else:
                    ax.scatter(r["users"],r["dB"],marker="v" if r["status"]=="at_most" else "^",color=color)
        if metric=="membership":
            ax.scatter(list(paper),[v[-1] for v in paper.values()],marker="s",edgecolors="#381c57",
                       facecolors="none",s=52,label="Ozates et al., Fig. 3",zorder=4)
        ax.set(xlabel="Active devices",xlim=(0,333),xticks=[0,50,100,150,200,250,300,320])
        ax.set_title(title,fontsize=12,pad=12)
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Required mean $E_b/N_0$ (dB)")
    fig.suptitle("100-bit reports   /   30,000 channel uses   /   single-antenna Gaussian channel",fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,.088))
    fig.text(.5,.063,"Bars show the measured grid bracket. Triangles mark open bounds. Published squares are digitized.",ha="center",fontsize=9)
    fig.text(.5,.023,"052 and 053 estimate activity and noise. DEC-38 knows the noise. The local paper receiver knows both.",ha="center",fontsize=9)
    for fmt in ("pdf","png"):
        fig.savefig(path/("required_ebn0_vs_load."+fmt),dpi=170)
    plt.close(fig)


def summarize(dest,records,code,labels,paper):
    dec,oz,base,target = labels
    thresholds,nodes,gains = [],[],[]
    extra = {}
    for k,(ids,plan,data) in records.items():
        table = audit(data,plan,dict.fromkeys(ids,k))
        for arm,grid in plan.items():
            values = means(ids,table,arm,grid)
            for d,x in zip(grid,values.transpose(1,0,2)):
                subset = [r for r in data if r["arm"]==arm and r["db"]==d]
                a = dict(zip(COLUMNS,x.mean(0)))
                nodes.append(dict(users=k,arm=arm,dB=d/100,frames=len(ids),miss=a["miss"],false=a["false"],
                                  membership=a["membership"],overlength=a["overlength"],severe=a["severe"],
                                  length=a["length"],seconds=a["seconds"],p95_s=np.quantile(x[:,11],.95),
                                  triggers=sum(r["trigger"] for r in subset),switches=sum(r["selected"] for r in subset),
                                  source=subset[0]["source"],extra_s=sum(r["extra"] for r in subset)))
        for metric,flag in [("service",False),("membership",True),("cap_bound","capped")]:
            curves = resample(ids,table,plan,membership=flag)
            for arm,q in curves.items():
                status,value = endpoint(q[0])
                lo,hi = interval(q[1:,0],q[1:,2])
                thresholds.append(dict(users=k,arm=arm,metric=metric,frames=len(ids),status=status,dB=value,
                                       left_dB=q[0,0],right_dB=q[0,2],lower95=lo,upper95=hi,
                                       open_draws=np.count_nonzero(~np.isfinite(q[1:,1]))))
                if status!="bracketed" and metric!="cap_bound":
                    f = base if arm==target else arm
                    step = 70 if k>=275 or k<=25 else 45
                    edge = min(plan[f])-step if status=="at_most" else max(plan[f])+step
                    group = extra.setdefault(k,{}).setdefault(f,[])
                    if edge not in group:
                        group.append(edge)
                        group.sort()
                if arm!=target:
                    loss = compare(q,curves[target])
                    gains.append(dict(users=k,reference=arm,metric=metric,frames=len(ids),saving_dB=loss["point"],
                                      lower95=loss["grid"][0],upper95=loss["grid"][1],open_draws=loss["censored"]))
    published = [dict(users=k,membership_dB=v[-1],prefix=v[0],chips=v[1],energies=" ".join(map(str,v[2])))
                 for k,v in paper.items()]
    dest.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        for name,rows in [("nodes",nodes),("thresholds",thresholds),("paired_savings",gains),("published",published)]:
            with (path/(name+".csv")).open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        plot(path,thresholds,labels,paper)
        (path/"edges.json").write_text(json.dumps(dict(release=code,extra=extra),indent=2)+"\n")
        for item in path.iterdir():
            item.replace(dest/item.name)
    print("Results",dest)
    print("Open endpoints",extra or "none")
