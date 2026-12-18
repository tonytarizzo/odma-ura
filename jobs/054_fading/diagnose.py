"""Re-score the Job 051 bridge and isolate the observation meter on the same received frames."""
from collections import Counter, defaultdict
import csv
import json
import sys

import numpy as np

import compare
import fading as f
import study
import summary


def bridge():
    rows = compare.load("bridge")
    for r in rows:
        if r["db"]!=2.15 or r["arm"]!="half":
            continue
        s,k,n = r["seed"],r["k"],r["n"]
        bank = f.geometry(s,n=n,quiet=round(1024*n/30000),spread="rotate",tagged=True,profile="half",r=18)
        obs,words,h,v = f.transmit(bank,s,k,r["db"],1,"unit")
        records = [json.loads(line) for line in (compare.ORIGINAL/f"{s}.jsonl").read_text().splitlines()]
        old, = [a for a in records if a["db"]==215]
        assert (old["seed"],old["k"],old["arm"])==(s,k,"shelf.diverse.blind")
        truth,returned = Counter(words),Counter(dict(old["action"]))
        errors = (truth-returned).total(),(returned-truth).total(),returned.total()
        assert errors==tuple(old["final"][key] for key in ("miss","false","length"))
        noise = np.random.default_rng([46102,s]).standard_normal(30000)
        if n==15000:
            signal = f.iq(f.waveform(bank,words).T@f.complex_view(h))
            np.testing.assert_allclose((obs.y-signal).T.ravel()/np.sqrt(v),noise,atol=1.e-12)
        vhat = float(np.mean(obs.y[n-bank.quiet:]**2))
        p,snr,llr = f.screen(bank,obs.y,1024,weighted=True,noise=vhat)
        q = np.count_nonzero(snr>=.46)
        added,tried = f.select(bank,[],p[:q],llr[:q],32,55.,f.Budget())
        assert [tried,len(added)]==r["rounds"][0]
        before_veto = sum(w in truth for w in added)
        assert (0 if r["veto"] else before_veto)==r["first_ok"], (s,n)
        prefix = Counter(w>>85 for w in words)
        yield dict(seed=s,uses=n,k=k,db=r["db"],old_miss=errors[0]/k,old_false=errors[1]/max(1,errors[2]),
                   shortlist=sum(prefix[i] for i in p),above_floor=sum(prefix[i] for i in p[:q]),
                   queried=sum(prefix[i] for i in p[:tried]),correct=before_veto,veto=r["veto"],miss=r["miss"]/k)


def meter():
    # Replay the same active positions and the exact stored returned labels. No change to the observation or decisions.
    bank = f.geometry(5436000,n=3200,quiet=109,spread="rotate",tagged=True,profile="half",r=18)
    d = bank.n-bank.quiet
    for seed,public,_,_ in study.plan("confirm"):
        for r in json.loads((study.OUT/"confirm"/f"{seed}.json").read_text()):
            k,m,law = r["k"],r["m"],r["law"]
            assert (public,r["bank"],r["arm"])==(5436000,5436000,"half")
            obs,words,h,v = f.transmit(bank,seed,k,r["db"],m,law)
            y = obs.y
            action = r["action"]
            assert (Counter(words)-Counter(action)).total()==r["miss"]
            residual = f.refit(bank,y,action)[0] if action else y
            variances = {str(q):np.mean(y[-q:]**2) for q in (8,32,64,109)}
            variances["post"] = np.sum(residual[:d]**2)/(2*m*(d-len(action)))
            for key,vhat in variances.items():
                raw = (np.sum(y[:d]**2)-2*d*m*vhat)/m
                if key=="109":
                    np.testing.assert_allclose([raw,vhat/v],[r["raw"],r["noise_ratio"]],atol=1.e-9)
                yield dict(seed=seed,k=k,law=law,meter=key,miss=r["miss"]/max(1,k),noise=abs(vhat/v-1.),mae=abs(raw-k))


def discovery():
    """First pass only. Reveal sent positions to the scorer after the ordinary shortlist has been formed."""
    for panel,arm,length in (("reference","half",256),("occupied_load","half512",512)):
        for r in compare.load(panel):
            k,s = r["k"],r["seed"]
            if r["arm"]!=arm or k not in (100,250,300):
                continue
            bank = f.geometry(s,n=3200,quiet=109,spread="rotate",tagged=True,profile="half",r=18,length=length)
            obs,words,_,_ = f.transmit(bank,s,k,r["db"],8)
            p,score,soft = f.screen(bank,obs.y,4096)
            floor = .46+.034*7
            rank = {j:i for i,j in enumerate(p)}
            hit = passed = usable = usable_passed = 0
            for word in words:
                prefix = word>>85
                if prefix not in rank:
                    continue
                i = rank[prefix]
                above = score[i]>=floor
                hit += 1
                passed += int(above)
                suffix,_ = f.tagged_path(soft[i],32,bank.checks[prefix],55.,32,18)
                if suffix==(word & ((1<<85)-1)):
                    usable += 1
                    usable_passed += int(above)
            assert r["first_ok"]<=usable_passed<=passed<=hit<=k
            yield dict(seed=s,k=k,bits=length,shortlisted=hit,clear=passed,usable=usable,usable_clear=usable_passed,
                       accepted=r["first_ok"])


def audit(name,source,keys):
    rows = list(source())
    with (compare.OUT/f"{name}.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    fields = [k for k in rows[0] if k not in (*keys,"seed")]
    for row in rows:
        groups[tuple(row[k] for k in keys)].append([row[k] for k in fields])
    print(*keys,"frames",*fields)
    for key,group in sorted(groups.items()):
        print(*key,len(group),*np.round(np.mean(group,axis=0),5))


def plot(nodes,thresholds,dest):
    """Common frame-level target. Show grid brackets, avoiding extrapolation past an open endpoint."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = {"half":"#00786b","paper":"#c05824","equal":"#7545a2"}
    names = {"half":"Fixed 054 · four levels","paper":"Local reconstruction","equal":"054 · equal energy"}
    markers = {"half":"o","paper":"s","equal":"D"}
    ink = "#112e42"
    fig,(left,right) = plt.subplots(1,2,figsize=(11.4,5.45),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.08,right=.973,top=.735,bottom=.235,wspace=.29)
    fig.text(.038,.922,"Energy to recover 100-bit reports",size=18,weight="bold",color=ink)
    fig.text(.038,.853,"8 receive antennas    /    3,200 complex uses    /    independent Rayleigh fading    /    10% combined error",
             size=10.5,color="#466074")
    for ax,title in ((left,"Required energy by load"),(right,"Measured errors at 250 devices")):
        ax.set_title(title,loc="left",color=ink,fontsize=12.4,pad=12,weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dfe7ec",lw=.8)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#bbcbd2")
        ax.tick_params(length=0,pad=6,labelsize=9.7,labelcolor="#476072")
    published, = left.plot(list(compare.MARKERS),list(compare.MARKERS.values()),color="#5d6985",lw=1.7,ls="--",
                           marker="^",ms=6,label="Published Fig. 5 (approx.)")
    handles = []
    missing = []
    for arm in ("half","equal","paper"):
        color = colors[arm]
        cells = sorted((r for r in thresholds if r["target"]=="sum10" and r["arm"]==arm),key=lambda r:r["k"])
        if not cells:
            continue
        k = np.array([r["k"] for r in cells])
        db = np.array([r["db"] for r in cells])
        for r in cells:
            if np.isfinite(r["db"]):
                left.plot([r["k"]]*2,[r["left"],r["right"]],color=color,lw=5,alpha=.22)
            else:
                missing.append(f"{names[arm]} K={r['k']}")
        line, = left.plot(k,db,color=color,lw=2,marker=markers[arm],ms=5.5,label=names[arm])
        handles.append(line)
        points = sorted((r for r in nodes if r["k"]==250 and r["arm"]==arm),key=lambda r:r["db"])
        x = [r["db"] for r in points]
        y = [100*r["combined"] for r in points]
        right.plot(x,y,color=color,lw=2,marker=line.get_marker(),ms=6)
    left.set(xticks=list(compare.MARKERS),xlabel="Active devices",ylabel="Required transmit $E_b/N_0$ (dB)")
    right.set(yscale="log",xlabel="Transmit $E_b/N_0$ (dB)",ylabel="Missed + false")
    right.set_xticks([-5.2,-4.8,-4.4,-4.,-3.6])
    right.axhline(10,color="#465b6c",ls="--",lw=1.1)
    right.set_yticks([1,2,5,10,20,50,100])
    right.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    right.minorticks_off()
    fig.legend(handles=handles+[published],loc="lower left",bbox_to_anchor=(.029,.057),ncol=4,frameon=False,fontsize=9.9)
    frames = sorted({r["frames"] for r in nodes})
    count = str(frames[0]) if len(frames)==1 else f"{frames[0]}–{frames[-1]}"
    note = f"{count} paired frames per point. Shaded bars show the tested energy brackets. Lower is better."
    if missing:
        note = "Unbracketed points omitted for "+", ".join(missing)+"."
    fig.text(.039,.028,note,color="#466074",fontsize=9.6)
    fig.savefig(dest/"energy.png",dpi=175)
    plt.close(fig)


def curves():
    rows = [r for k in compare.GRIDS for panel in ("grid","equal") for r in compare.load(f"{panel}{k}")]
    dest = compare.OUT/"curves"
    nodes,paired,thresholds = summary.summarize(rows,dest,verbose=False)
    plot(nodes,thresholds,dest)
    for r in thresholds:
        if r["target"] in ("joint","sum10"):
            print(r["k"],r["target"],r["arm"],*[round(r[key],3) for key in ("db","left","right","lo95","hi95")])


def controls():
    # Combine supplementary controls with the archived decisions on the identical draws.
    for dest,panels in {"array50":("fifty","fifty_controls"),"transfer":("lengths","long_grid","formats_long","occupied"),
                        "original":("bridge","bridge_pilot","bridge_known"),"tags":("checks","budget"),
                        "variants":("reference","sensitivity","occupied_load","occupied_floor"),"spatial":("directions","array")}.items():
        rows = [r for panel in panels for r in compare.load(panel)]
        summary.summarize(rows,compare.OUT/dest,verbose=False)
        print(dest,len(rows),"decisions")


if __name__=="__main__":
    if "curves" in sys.argv:
        curves()
    if "controls" in sys.argv:
        controls()
    if "discovery" in sys.argv:
        compare.build_worker()
        audit("discovery",discovery,("k","bits"))
    if "meter" in sys.argv or len(sys.argv)==1:
        audit("meter",meter,("k","law","meter"))
    if "bridge" in sys.argv or len(sys.argv)==1:
        compare.build_worker()
        audit("bridge",bridge,("uses",))
