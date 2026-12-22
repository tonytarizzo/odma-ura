"""Validate GMAC actions, compare shortlist controls and draw the 250-user readback."""
from collections import Counter
from csv import DictWriter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from groups import OUT, SEEDS, word


def load(k,arm,db):
    mask = (1<<(87 if arm.endswith("13") else 86))-1
    rows = []
    for seed in SEEDS[:24] if k==150 else SEEDS:
        path = OUT / f"{k}-{seed}-{arm}-{db}.json"
        if arm=="adapt" and not path.exists():
            path = OUT.parent / "gmac_check/runs" / f"250-14-{seed}-adapt-{db}.json"
        r = json.loads(path.read_text())
        bits = np.random.default_rng([46101,seed]).integers(2,size=(k,100),dtype=np.uint8)
        truth, out = [word(b) for b in bits], r["action"]
        if (r["k"],r["seed"],r["arm"],r["db"])!=(k,seed,arm,db) or sum(r["rounds"])!=len(out):
            raise ValueError(f"Invalid identity or rounds in {path}")
        if r.get("bank",seed)!=(5219100+k if arm.startswith("fixed") else seed):
            raise ValueError(f"Unexpected bank in {path}")
        suffix = {w&mask for w in out}
        miss = sum(w not in out for w in truth)
        capped = sum(w not in out[:k] for w in truth)
        false = (Counter(out)-Counter(truth)).total()
        short = sum((w&mask) not in suffix for w in truth)
        if (miss,short,false,capped)!=(r["miss"],r["suffix"],r["false"],r.get("capped",capped)):
            raise ValueError(f"Invalid scores in {path}")
        rows.append([miss/k,short/k,capped/k,false/max(1,len(out)),len(out)>k,2*miss>=k,r["rounds"][0],len(r["rounds"])])
    return np.asarray(rows)


def crossing(grid,scores):
    last = np.where(scores>.05,np.arange(len(grid)),-1).max(1)
    mid = np.full(len(last),np.nan)
    ok = np.flatnonzero((last>=0)&(last<len(grid)-1))
    j = last[ok]
    mid[ok] = grid[j]+(grid[j+1]-grid[j])*(scores[ok,j]-.05)/(scores[ok,j]-scores[ok,j+1])
    return mid


def main():
    panels = [(250,"adapt",[270,280,290,295,300,305,310,320,330,350]),
              (250,"groups",[270,280,290,295,300,310,315,320,330,350]),
              (250,"first20",[270,290,300]),(250,"keep20",[270,290,300]),(250,"fixed",[270]),
              (150,"fixed13",[100,110]),(150,"fixed",[110]),(300,"fixed",[370]),
              (150,"groups13",[100,110]),(150,"groups",[100,110])]
    fields = ["miss","suffix","capped","false","over_k","severe","first","passes"]
    output, thresholds = [], {}
    draws = np.random.default_rng(52191).integers(48,size=(5000,48))
    fig,ax = plt.subplots(figsize=(8.8,4.3))
    fig.subplots_adjust(left=.088,right=.975,bottom=.16,top=.84)
    for k,arm,dbs in panels:
        x = np.array(dbs)/100
        data = np.array([load(k,arm,db) for db in dbs])
        for db,block in zip(x,data):
            output.append(dict(k=k,arm=arm,db=db,frames=len(block),**dict(zip(fields,block.mean(0)))))
        if k!=250 or arm not in ("adapt","groups"):
            continue
        y = data[:,:,0].T
        scores = np.vstack([y.mean(0),y[draws].mean(1)])
        mid = thresholds[arm] = crossing(x,scores)
        print(arm,"estimate, bootstrap percentiles, fraction unbracketed",mid[0],np.nanquantile(mid[1:],[.025,.975]),
              np.mean(~np.isfinite(mid[1:])),"capped",crossing(x,data[:,:,2].mean(1)[None,:])[0])
        name,color,marker = (("Earlier adaptation","#226280","o") if arm=="adapt" else ("Three-group rules","#B95033","s"))
        ax.plot(x,100*scores[0],color=color,marker=marker,ms=4,label=f"{name}   {mid[0]:.2f} dB")
        ax.vlines(mid[0],0,5,ls=":",lw=1.3,color=color)
    diff = thresholds["groups"][1:]-thresholds["adapt"][1:]
    print("paired change, bracketed replicates",np.nanquantile(diff,[.025,.975]),np.isfinite(diff).mean())
    with (OUT/"points.csv").open("w",newline="") as dest:
        writer = DictWriter(dest,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    ax.axhline(5,color="#556674",ls="--",lw=1)
    ax.scatter([2.70],[5],marker="*",s=160,c="#167556",zorder=4,label="Published Fig. 3   ≈2.70 dB")
    ax.set(xlabel=r"Transmit $E_b/N_0$ (dB)",ylabel="Full-message misses (%)",ylim=(0,38))
    ax.set_title("Gaussian channel    |    250 users, 48 paired frames per energy",loc="left",weight="bold",pad=14)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color="#E1E9E9")
    ax.legend(frameon=True,facecolor="white",framealpha=1,edgecolor="white")
    fig.savefig(OUT/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
