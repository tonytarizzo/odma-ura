"""Read local 512-sign screening curves on the sixteen matched 057 frames at each light load."""
import json
from collections import Counter
from unittest.mock import patch

import grid58 as g
import cluster57 as c
import report58 as compare
import report57 as report


def read(src):
    expected = {50:.25,100:.40}
    frames = {k:[[] for _ in range(16)] for k in expected}
    for row in map(json.loads,src.read_text().splitlines()+src.with_name('author.jsonl').read_text().splitlines()):
        k = row["k"]
        frames[k][row["i"]].append(row)
    for k,db in expected.items():
        author = next(p for p in g.gaussian() if p.k==k and p.kind=="author")
        joint = next(p for p in g.gaussian() if p.k==k and p.kind=="gaussian")
        grid = Counter([(a,x) for a in ("log13","author","capped") for x in (-.1,.05,.15,.25,.40,.55,.75)]+
                       [("log12",db),("abs13",db)])
        for i,rows in enumerate(frames[k]):
            if Counter((r["arm"],r["db"]) for r in rows)!=grid or any(r["seed"]!=author.seeds(i)[0] for r in rows):
                raise ValueError("Incomplete or mismatched local screen")
            paper = {r["db"]:r["action"] for r in rows if r["arm"]=="author"}
            shared = [r for r in c.read(c.g.OUT/g.PRIOR,author,i,g.PRIOR) if r["arm"]=="author" and r["db"] in paper]
            if len(shared)<2 or any(paper[r["db"]]!=r["action"] for r in shared):
                raise ValueError("Paper reconstruction mismatch on repeated operating point")
            rows[:] = [r for r in rows if r["arm"] in ("log13","author")]
            rows.extend(r for r in c.read(c.g.OUT/g.PRIOR,joint,i,g.PRIOR) if r["arm"]=="joint")
        with patch.object(report,"compare",compare.compare):
            yield report.estimate(author,frames[k])



def plot(folder,nodes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,2,sharey=True,figsize=(9,3.9))
    fig.subplots_adjust(top=.75,bottom=.21,left=.095,right=.975,wspace=.10)
    for ax,k,point in zip(axes,(50,100),(.25,.40)):
        ax.set_title(f"{k} active devices",loc="left",fontsize=11,fontweight="bold")
        ax.axhline(5,ls="--",lw=1,color="#657080",label="5% target")
        for arm,color,label in (("author","#C26B26","Local paper receiver"),("log13","#08787D","Blind 512-sign design")):
            rows = [r for r in nodes if r["k"]==k and r["arm"]==arm]
            ax.plot([x["db"] for x in rows],[100*x["miss"] for x in rows],"-o",ms=4,lw=2,color=color,label=label)
        ax.plot(point,5,marker="*",ms=14,color="#243653",markeredgecolor="white",label="Published point (approx.)")
        ax.set(yscale="log",xlim=(-.13,.78),ylim=(.55,85),xticks=[-.1,0,.2,.4,.6,.75])
        ax.set_yticks([1,2,5,10,20,50],labels=["1","2","5","10","20","50"])
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Missed reports (%)")
    fig.supxlabel(r"Transmit $E_b/N_0$ (dB)",y=.055,fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncols=4,fontsize=9,frameon=False)
    fig.savefig(folder/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    folder = g.OUT/"light"
    folder.mkdir(exist_ok=True,parents=True)
    for name,parts in zip(("nodes","thresholds","paired"),zip(*read(g.OUT/"curve.jsonl")),strict=True):
        rows = [r for part in parts for r in part]
        report.write(folder/f"{name}.csv",rows)
        if name=="nodes":
            plot(folder,rows)
        if name=="paired":
            for r in rows:
                if r["test"] in ("miss05","service") and r["candidate"]=="log13":
                    print(r["panel"],r["test"],r["control"],*[round(r[x],3) for x in ("saving","low","high")])
