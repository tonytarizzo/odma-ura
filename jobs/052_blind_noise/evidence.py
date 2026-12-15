"""Verify final multisets and compare paired whole-frame thresholds. Retain open brackets."""
from argparse import ArgumentParser
import json

import numpy as np

from experiment import OUT, plan, read, verify
from curve_stats import audit, compare, interval, means, resample


def prior(seeds):
    import curves
    arms = {"cascade": curves.LOWER_GRID, "dec24": curves.GRID, "joint": curves.LOWER_GRID}
    release, codes = curves.release(arms)
    if release != "9c4af51dc9274eec1360040b53ce7a198b4653ef6212865e6357cb8822dc7eb0":
        raise ValueError("Expected the original 048 source release")
    for arm, db in arms.items():
        for s in seeds:
            if curves.HIGH[s] != 250:
                raise ValueError("Expected K250")
            path = curves.filename(curves.CLUSTER, arm, s, codes[arm], db)
            for row in curves.read(path, arm, s, 250, codes[arm], db):
                verify(row)
                yield dict(row, bank_seed=s)


def paired_ci(diff):
    n = len(diff)
    weights = np.random.default_rng(52048).multinomial(n, np.full(n,1/n), 10000)/n
    return np.quantile(weights@diff,[.025,.975],axis=0).T


def print_curve(rows, seeds, candidate, compare_to=None):
    k, = {r["k"] for r in rows}
    arms = {name: sorted({r["db"] for r in rows if r["arm"] == name}) for name in sorted({r["arm"] for r in rows})}
    table = audit(rows, arms, dict.fromkeys(seeds,k))
    if any(r["seed"] != r["bank_seed"] for r in rows):
        raise ValueError("Whole-frame bootstrap needs fresh independent placement banks")
    for name, dbs in arms.items():
        x = means(seeds,table,name,dbs)
        if name in ("cascade","dec24","joint"):
            continue
        print(name, len(x), "per node, dB miss false severe mean/p95 incl setup, MAE, mean calls 128/512/4096")
        for db,y in zip(dbs, x.transpose(1,0,2)):
            a = y.mean(0)
            print(db,*np.round([*(100*a[[0,1,4]]),a[11],np.quantile(y[:,11],.95),a[6],*a[12:15]],4))
    for metric in (False, True, "capped"):
        curves = resample(seeds,table,arms,membership=metric)
        print("joint" if not metric else "membership" if metric is True else "capped",k)
        for name, curve in curves.items():
            print(name,"point and grid", np.round(curve[0],5), np.round(interval(curve[1:,0],curve[1:,2]),5))
            if name != candidate:
                loss = compare(curves[candidate],curve)
                print("candidate minus",name,"est, grid-aware interval, paired linear, censored",
                      np.round([loss["point"],*loss["grid"],*loss["linear"]],5), int(loss["censored"]))
    if compare_to:
        for db in sorted(set(arms[candidate]) & set(arms[compare_to])):
            a,b = (means(seeds,table,name,[db])[:,0,:] for name in (candidate,compare_to))
            d = 100*(a-b)[:,[0,1]]
            print(db,"miss/false difference (pp) and separate intervals",np.round(d.mean(0),3),np.round(paired_ci(d),3),
                  "mean/p95 time ratios", np.round([a[:,11].mean()/b[:,11].mean(),
                                                     np.quantile(a[:,11],.95)/np.quantile(b[:,11],.95)],3))


def load_panel(panel, label):
    path = OUT/f"{panel}-{label}.jsonl"
    with path.open() as f:
        arms = sorted({json.loads(line)["arm"] for line in f})
    if not arms:
        raise ValueError("Empty results")
    jobs = plan(panel,arms)
    rows = read(path,jobs)
    return jobs, rows


def review(rows, candidate):
    """Counterfactual with the retry disabled. Identical actions need no replay."""
    from unittest.mock import patch
    import blind
    from experiment import block
    if not candidate.endswith(".safe.blind"):
        raise ValueError("Expected the count-triggered receiver")
    blind.scl.install()
    changes = {}
    for r in rows:
        if r["arm"] != candidate or not r["changed"]:
            continue
        if not r["retry"]:
            raise ValueError("Changed an action without a retry")
        job = r["k"], {candidate:[r["db"]]}, r["bank_seed"]
        with patch.object(blind,"stdtrit",return_value=np.inf):
            before, = block((r["seed"],job))
        np.testing.assert_allclose(before["statistic"],r["statistic"],atol=1.e-9,rtol=1.e-10)
        if before["retry"] or before["swaps"] != r["swaps"]:
            raise ValueError("Changed the first search")
        changes[r["seed"],r["db"]] = [before["final"][key]-r["final"][key] for key in ("miss","false")]
    return changes


def diagnostic(rows, candidate, changes=None):
    print("K db n, raw K / estimate / length MAE, relative v MAE % opening / post-fit, retries changed swaps vetoes clips")
    if changes is not None:
        print("Last columns give misses and false copies saved, frames helped and harmed by miss count")
    for k,db in sorted({(r["k"],r["db"]) for r in rows if r["arm"] == candidate}):
        a = [r for r in rows if r["k"] == k and r["arm"] == candidate and r["db"] == db]
        counts = np.array([[r["initial"],r["estimate"],r["final"]["length"]] for r in a])
        var = np.array([[r["relative"], r["after"]] for r in a])
        keys = ["retry","changed","swaps","veto","clipped"]
        diff = []
        if changes is not None:
            x = np.array([changes.get((r["seed"],db),(0,0)) for r in a])
            diff = [*x.sum(0).astype(int), (x[:,0]>0).sum(), (x[:,0]<0).sum()]
        print(k,db,len(a),np.round(np.r_[np.abs(counts-k).mean(0),100*np.abs(var-1.).mean(0)],3),
              *[sum(r[j] for r in a) for j in keys],*diff)


def operating(rows, candidate):
    for k in sorted({r["k"] for r in rows}):
        print("load", k, "n, miss/false/severe/idle %, initial/reported MAE, relative v MAE, mean/p95 s, vetoes and clips")
        g = [r for r in rows if r["k"] == k]
        x = {}
        for arm in sorted({r["arm"] for r in g}):
            a = sorted([r for r in g if r["arm"] == arm], key=lambda r:r["seed"])
            x[arm] = y = np.stack(list(map(verify,a)))
            print(arm,len(a),np.round([*(100*y[:,[0,1,4,3]].mean(0)), y[:,6].mean(),
                  np.mean([abs(r["reported"]-k) for r in a]),100*np.mean([abs(r["relative"]-1) for r in a]),
                  y[:,11].mean(),np.quantile(y[:,11],.95)],4),sum(r["veto"] for r in a),sum(r["clipped"] for r in a))
        if all(r["seed"] == r["bank_seed"] for r in g):
            for arm,b in x.items():
                if arm != candidate:
                    d = 100*(x[candidate][:,:2]-b[:,:2])
                    print("delta vs",arm,np.round(d.mean(0),3),np.round(paired_ci(d),3))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panel")
    p.add_argument("label")
    p.add_argument("candidate")
    p.add_argument("--reference")
    p.add_argument("--controls",nargs="+",default=[])
    p.add_argument("--review",action="store_true")
    args = p.parse_args()
    jobs,rows = load_panel(args.panel,args.label)
    for label in args.controls:
        more,g = load_panel(args.panel,label)
        if set(jobs) != set(more) or {r["arm"] for r in rows} & {r["arm"] for r in g}:
            raise ValueError("Expected different arms on matching frames")
        rows += g
    if args.candidate.endswith(".safe.blind"):
        diagnostic(rows,args.candidate,review(rows,args.candidate) if args.review else None)
    if args.panel == "paired":
        rows += list(prior(jobs))
    if args.panel in ("paired","fresh"):
        print_curve(rows,list(jobs),args.candidate,args.reference)
    elif args.panel in ("quiet","offgrid"):
        for db in sorted({r["db"] for r in rows}):
            print("centidB",db)
            operating([r for r in rows if r["db"] == db],args.candidate)
    else:
        operating(rows,args.candidate)
