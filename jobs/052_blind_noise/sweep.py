"""Paired full receiver measurements for the fixed transmitter study."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import perf_counter

import numpy as np

import stable
from blind import Frame, OUT, radio, scl
from experiment import read, summarize, verify
from paired import schedule

DATA = OUT/"stability"
BLIND = "shelf.complete.blind"
CAL = "shelf.complete.cal"
DIVERSE = "shelf.diverse.blind"


def plan(panel, arms):
    if panel in ("fresh","paired","range","sparse"):
        from experiment import plan as previous
        return previous(panel,arms)
    cases = [(250,215),(300,300),(320,350)]
    if panel=="stall":
        jobs = {5221000+i:(320 if i%4==0 else 300,dict.fromkeys(arms,[350 if i%4==0 else 300]),5221000+i)
                for i in (28,36,16,76,24,27,31,11,12,4)}
        jobs.update({s:(250,dict.fromkeys(arms,[217]),s) for s in (5220004,5220009)})
        return jobs
    if panel=="screen":
        return {s:(k,dict.fromkeys(arms,[db]),s) for s,(k,db) in enumerate(cases*8,5300101)}
    if panel=="stress":
        return {s:(k,dict.fromkeys(arms,[db]),s) for s,(k,db) in enumerate(cases*16,5300201)}
    if panel=="bridge":
        seeds = [5300119,5300122,5300201,5300204,5300207,5300101,5300104,5300110]
        return {s:(250,dict.fromkeys(arms,[225]),s) for s in seeds}
    if panel=="guard":
        return {s:(k,dict.fromkeys(arms,[db]),s) for s,(k,db) in enumerate([(250,225),*cases[1:]]*12,5300501)}
    if panel in ("anchor","repeat","confirm"):
        seed = dict(anchor=5310001,repeat=5320001,confirm=5330001)[panel]
        cases = [(250,225),(300,300),(320,350)]
        return {s:(k,dict.fromkeys(arms,[db]),s) for s,(k,db) in enumerate(cases*32,seed)}
    if panel=="transfer":
        cases = [(225,200),(249,225),(251,225),(275,250)]
        return {s:(k,dict.fromkeys(arms,[db]),s) for s,(k,db) in enumerate(cases*24,5311001)}
    if panel=="follow":
        cases = [(250,225),(275,250),(300,300),(320,375)]+[(320,350)]*4
        return {s:(k,dict.fromkeys(arms,[db]),s) for s,(k,db) in enumerate(cases*32,5340001)}
    if panel=="margin":
        return {s:(k,dict.fromkeys(arms,[275]),bank) for s,(k,_,bank) in plan("follow",arms).items() if k==275}
    if panel=="fixed":
        cases = [(250,225),(300,300),(320,350)]
        return {s:(k,dict.fromkeys(arms,[db]),5312999) for s,(k,db) in enumerate(cases*16,5312001)}
    if panel in ("high","pairs"):
        start = 5300401 if panel=="high" else 5350001
        return {s:(k,dict.fromkeys(arms,[1000,2000]),s) for s,k in enumerate([250,320]*16,start)}
    raise ValueError(panel)


def evaluate(m, setup, seed, k, db, bank, name):
    profile,method,mode = name.split(".")
    obs, labels = radio.transmit(m,0,seed,k,db/100)
    frame = Frame(m,obs.y)
    start = perf_counter()
    if method=="safe" and mode in ("blind","cal"):
        if mode=="blind":
            action,meta = stable.blind.run(frame,method="safe")
        else:
            action,meta = stable.blind.calibrated(frame,obs.noise_var,"safe")
    elif mode=="blind":
        action,meta = stable.run(frame,method=method)
    elif mode=="cal":
        action,meta = stable.recover(frame,method,obs.noise_var)
    else:
        raise ValueError(mode)
    seconds = perf_counter()-start
    row = dict(seed=seed,bank_seed=bank,k=k,db=db,arm=name,setup=setup,seconds=seconds,calls=meta["calls"],
               estimate=meta["estimate"],reported=meta["estimate"],initial=meta["initial"],relative=meta["vhat"]/obs.noise_var,
               veto=meta["veto"],clipped=meta["clipped"],after=meta["updated"]/obs.noise_var,rounds=meta.get("rounds",[]),
               action=sorted(action.items()),final=radio.score(labels,action),basis=meta.get("basis",{}))
    if "first" in meta:
        row.update(first=meta["first"],retry=meta["retry"],moves=meta["moves"])
    if "before" in meta:
        row.update(before=meta["before"],swapped=meta["swapped"],last=meta["last"])
    if "stalled" in meta:
        row["stalled"] = meta["stalled"]
    if "entry" in meta:
        fields = ("entry","extra_seconds","shift","alternative","pair_tries","primary","diversity_seconds")
        row.update({j:meta[j] for j in fields if j in meta})
        if "entry_stats" in meta:
            original = meta["entry_stats"]
            row["entry_stats"] = dict(calls=original["calls"],basis=original.get("basis",{}),veto=original["veto"],
                                      after=original["updated"]/obs.noise_var)
    verify(row)
    return row


def block(task):
    seed,(k,arms,bank) = task
    rows = []
    order = list(schedule(arms,seed))
    for profile in dict.fromkeys(name.split(".")[0] for name,_ in order):
        start = perf_counter()
        m = stable.geometry(bank,profile)
        setup = perf_counter()-start
        for name,d in order:
            if name.split(".")[0]==profile:
                rows.append(evaluate(m,setup,seed,k,d,bank,name))
        del m
    return rows


def measure(path, jobs, workers):
    DATA.mkdir(exist_ok=True,parents=True)
    with path.open("x") as stream, ProcessPoolExecutor(workers,initializer=scl.install) as pool:
        tasks = [pool.submit(block,item) for item in jobs.items()]
        try:
            for task in as_completed(tasks):
                for row in task.result():
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
        finally:
            for task in tasks:
                task.cancel()


def stalled():
    """Conditional diagnostic. Freeze each stalled residual while trying alternate payload searches."""
    from collections import Counter
    from copy import copy
    from unittest.mock import patch
    from stable import Projected, Tree, basis, feedback, geometry, peel, project, subtract

    scl.install()
    found = Counter()
    for i in (28,36,16,76,24,27,31):
        s = 5221000+i
        k,db = (320,3.5) if i%4==0 else (300,3.)
        m = geometry(s,"slope")
        received,labels = radio.transmit(m,0,s,k,db)
        obs,raw,_,_ = project(Frame(m,received.y))
        action,_ = peel(obs,raw,"peel",False)
        left = Counter(labels)-action
        h = min(320,round(raw)+6)-action.total()
        scenario = radio.PolarScenario(obs.model,obs.y,320,obs.noise_var)
        law = Tree(m.code)
        with patch.object(feedback,"Derivative",lambda maximum:law):
            bank = Projected(scenario,subtract(obs,action),h,True,method="joint")
        g = basis.generator(m.code)
        code = copy(m.code)
        for p in np.argsort(-bank.rank,kind="stable")[:120]:
            found["queries"] += 1
            found["occupied"] += int(any(w>>m.b==p for w in left))
            llr = bank.llr(p,True)
            soft = llr.copy()
            soft[0] = 1024.
            for name in (128,512,1024,2,3,100000):
                if name in (128,512,1024):
                    code.list_size = name
                    data,_ = code.decode_list(soft)
                    if not len(data):
                        continue
                    payload = data[0]
                else:
                    payload,_ = basis.search(g,llr,name)
                gain,own = stable.blind.receiver.evidence(bank,p,llr,payload)
                if gain>=100*np.log(2.)-np.log(h):
                    real = m.word(p,payload) in left
                    for margin in (-np.inf,0.,2.):
                        if own>=m.b*np.log(2.)+margin:
                            found[name,margin,real] += 1
        del bank,m,obs,scenario,received
    print("queries, occupied",found["queries"],found["occupied"])
    for name in (128,512,1024,2,3,100000):
        print(name,"true / false at blank only, +0, +2",
              *[(found[name,t,True],found[name,t,False]) for t in (-np.inf,0.,2.)])


def compare(rows, lead):
    """Pair decisions by independent frame. Repeated banks are conditional checks only."""
    from curve_stats import truth
    from evidence import paired_ci
    from scipy.stats import beta

    for k,db in sorted({(r["k"],r["db"]) for r in rows}):
        g = [r for r in rows if (r["k"],r["db"])==(k,db)]
        groups = {name:sorted((r for r in g if r["arm"]==name),key=lambda r:r["seed"]) for name in {r["arm"] for r in g}}
        a = groups.pop(lead)
        ix = [(r["seed"],r["bank_seed"]) for r in a]
        if len(set(ix))!=len(a):
            raise ValueError("Repeated receiver decision")
        x = np.stack([verify(r) for r in a])
        n = len(a)
        severe = int(x[:,4].sum())
        independent = len({bank for _,bank in ix})==n
        upper = beta.ppf(.95,severe+1,n-severe) if severe<n else 1.
        print(k,db,lead,n,"severe, one-sided upper %",severe,round(100*upper,3) if independent and k else "na",
              "raw count / length MAE, v MAE opening / after, mean probes",np.round([
                  np.mean([abs(r["initial"]-k) for r in a]),np.mean(abs(x[:,18]-k)),
                  *[100*np.mean([abs(r[j]-1) for r in a]) for j in ("relative","after")],
                  np.mean([r.get("basis",{}).get("probes",0) for r in a])],3))
        if any("first" in r for r in a):
            first = [radio.score(truth(r["seed"],k)[0],dict(r.get("first",r["action"]))) for r in a]
            diff = np.array([[f[j]-r["final"][j] for j in ("miss","false")] for f,r in zip(first,a)])
            print("  retries, moves, misses and false saved, frames better/worse by misses",
                  sum(r.get("retry",0) for r in a),sum(len(r.get("moves",())) for r in a),
                  diff.sum(0),sum(diff[:,0]>0),sum(diff[:,0]<0))
        if any("before" in r for r in a):
            print("  actions (miss, false, severe): first / reviewed / substitutions / late / final")
            for key in ("first","before","swapped","stalled","action"):
                errors = []
                for r in a:
                    action = r.get(key,r["action"])
                    if len(dict(action))!=len(action):
                        raise ValueError("Duplicate key in intermediate action")
                    v = radio.score(truth(r["seed"],k)[0],dict(action))
                    errors.append((v["miss"],v["false"],2*v["miss"]>=k))
                print("   ",key,np.sum(errors,axis=0))
            print("  wide restarts",sum("stalled" in r for r in a),"p95/worst seconds",
                  np.round([np.quantile(x[:,11],.95),x[:,11].max()],2))
        for label,b in sorted(groups.items()):
            if ix!=[(r["seed"],r["bank_seed"]) for r in b]:
                raise ValueError("Unpaired actions")
            y = np.stack([verify(r) for r in b])
            diff = (x-y)[:,[0,1]]*100
            print("  minus",label,"miss / false pp",np.round(diff.mean(0),3),
                  "95%",np.round(paired_ci(diff),3).ravel() if independent else "conditional only",
                  "mean/p95 time ratios",np.round([x[:,11].mean()/y[:,11].mean(),
                                                  np.quantile(x[:,11],.95)/np.quantile(y[:,11],.95)],3))


def saved(panel, tag, arms=(BLIND,)):
    return read(DATA/f"{panel}-{tag}.jsonl",plan(panel,arms))


def pair_report(rows):
    from collections import Counter
    from curve_stats import truth
    for k,db in sorted({(r["k"],r["db"]) for r in rows}):
        items = []
        for r in rows:
            if (r["k"],r["db"])!=(k,db):
                continue
            verify(r)
            words,_ = truth(r["seed"],k)
            shared = Counter(w>>85 for w in words)
            old = Counter(dict(r["entry"]))
            new = Counter(dict(r["action"]))
            a = radio.score(words,old)
            b = r["final"]
            if old-new or (new.total()-old.total())%2:
                raise ValueError("Expected only pair additions")
            unresolved = sum(shared[w>>85]>1 for w in (Counter(words)-old).elements())
            items.append([a["miss"],a["false"],unresolved,b["miss"],b["false"],r["pair_tries"],new!=old,r["extra_seconds"]])
        x = np.array(items)
        print(k,db,len(items),"miss/false before, old shared misses, after miss/false, queries, changed, extra s mean/p95",
              x[:,:-1].sum(0).astype(int),np.round([x[:,-1].mean(),np.quantile(x[:,-1],.95)],4))


def revisit(rows,guard=False,combined=False):
    """Apply just the two-user step to a completed receiver. Reconstruct the entire physical frame."""
    from collections import Counter
    from itertools import groupby
    new = []
    for seed,group in groupby(sorted(rows,key=lambda r:r["bank_seed"]),key=lambda r:r["bank_seed"]):
        m = stable.geometry(seed,"shelf")
        for r in group:
            if r["arm"] not in ((BLIND,DIVERSE) if combined else (BLIND,CAL)):
                raise ValueError("Expected the locked four levels")
            verify(r)
            obs,labels = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
            frame = Frame(m,obs.y)
            action = Counter(dict(r["action"]))
            time = r["seconds"]
            if combined and r["arm"]==BLIND:
                _,_,_,info = stable.project(frame)
                action,meta = stable.diversify(frame,action,dict(info,calls=r["calls"]))
                time += meta["extra_seconds"]
            out,stats = stable.check_pairs(frame,action,{},guard or combined)
            name = "shelf.robust.blind" if combined else r["arm"].replace(".complete.",".certified." if guard else ".pairs.")
            result = dict(r,arm=name,action=sorted(out.items()),final=radio.score(labels,out),seconds=time+stats["extra_seconds"])
            result.update(stats)
            if "updated" in stats:
                result["after"] = result.pop("updated")/obs.noise_var
            new.append(result)
        del m
    return new


def collision_checks(*, guarded_only=False):
    from curve_stats import truth
    print("16 fresh high-SNR frames per load at two energies")
    rows = saved("pairs","witness",["shelf.pairs.blind"])
    pair_report(rows)
    before = []
    for r in rows:
        score = radio.score(truth(r["seed"],r["k"])[0],dict(r["entry"]))
        before.append(dict(r,action=r["entry"],final=score,seconds=r["seconds"]-r["extra_seconds"],arm=BLIND))
    print("Require rank on reliable sites")
    cautious = revisit(before,guard=True)
    pair_report(cautious)
    summarize(cautious)
    if not guarded_only:
        print("High-SNR development replays")
        pair_report(revisit(saved("high","bright")))
    print("Nominal replay of all blind confirmations")
    rows = saved("repeat","final",[BLIND,CAL])+saved("confirm","hold",[BLIND,CAL])
    for guard in ((True,) if guarded_only else (False,True)):
        print("Require rank on reliable sites",guard,flush=True)
        pair_report(revisit([r for r in rows if r["arm"]==BLIND],guard=guard))


def revisit_retry(r):
    """Only the final action is remeasured. Preserve original timings as an entry reference."""
    from collections import Counter
    new = dict(r,arm=DIVERSE)
    if 3*r["initial"]<=4*r["final"]["length"]:
        return new
    m = stable.geometry(r["bank_seed"],"shelf")
    obs,labels = radio.transmit(m,0,r["seed"],r["k"],r["db"]/100)
    frame = Frame(m,obs.y)
    _,_,_,info = stable.project(frame)
    np.testing.assert_allclose(info["initial"],r["initial"],rtol=1.e-13)
    np.testing.assert_allclose(info["vhat"]/obs.noise_var,r["relative"],rtol=1.e-13)
    action,meta = stable.diversify(frame,Counter(dict(r["action"])),dict(info,calls=r["calls"]))
    new.update(action=sorted(action.items()),final=radio.score(labels,action),extra_seconds=meta["extra_seconds"])
    if "shift" in meta:
        new["shift"] = meta["shift"]
    return new


def retry_curve(workers=None):
    """Post hoc paired threshold. Use no replay timings or call counts for cost comparisons."""
    from evidence import load_panel, print_curve
    from pbs import prior
    original = saved("paired","baseline")
    path = DATA/"paired-retry.jsonl"
    if workers:
        with path.open("x") as f, ProcessPoolExecutor(workers,initializer=scl.install) as pool:
            jobs = [pool.submit(revisit_retry,r) for r in original if 3*r["initial"]>4*r["final"]["length"]]
            for job in as_completed(jobs):
                print(json.dumps(job.result(),allow_nan=False),file=f,flush=True)
    with path.open() as f:
        extra = list(map(json.loads,f))
    lead = {(r["seed"],r["db"]):r for r in extra}
    rows = []
    for r in original:
        if 3*r["initial"]>4*r["final"]["length"]:
            x = lead.pop((r["seed"],r["db"]))
            if x["arm"]!=DIVERSE or x["bank_seed"]!=r["bank_seed"] or x["initial"]!=r["initial"]:
                raise ValueError("Wrong replay")
        else:
            x = dict(r,arm=DIVERSE)
        rows.append(x)
    if lead or len(extra)!=sum(3*r["initial"]>4*r["final"]["length"] for r in original):
        raise ValueError("Unexpected replay")
    for db in sorted({r["db"] for r in rows}):
        g = [(r,t) for r,t in zip(rows,original) if r["db"]==db]
        print(db,"retried, changed, misses saved, false saved",sum("shift" in r for r,t in g),
              sum(r["action"]!=t["action"] for r,t in g),*[sum(t["final"][j]-r["final"][j] for r,t in g) for j in ("miss","false")])
    print("Only errors and thresholds. Times and call counts for replayed rows are from the original path.")
    seeds = list(plan("paired",[BLIND]))
    print_curve(rows+original+list(prior(seeds))+load_panel("paired","locked")[1],seeds,DIVERSE,BLIND)


def retry_check():
    """Retrospective only. The count lower limit never exceeds the positive part of the raw estimate."""
    scl.install()
    panels = [saved("repeat","final",[BLIND,CAL])+saved("confirm","hold",[BLIND,CAL]),
              saved("transfer","middle"),saved("range","match"),saved("fixed","common")]
    for group in panels:
        rows = []
        for r in group:
            if r["arm"]!=BLIND:
                continue
            new = revisit_retry(r)
            if "shift" in new:
                print(r["seed"],r["k"],r["db"],"old / new misses, false copies, added seconds",
                      *[(q["final"]["miss"],q["final"]["false"]) for q in (r,new)],round(new["extra_seconds"],2),flush=True)
            rows.append(new)
        print("Replay errors only, times below belong to the original decisions")
        summarize(rows)


def timing(measure=False):
    """Charge the original DEC and 049 implementations on the same machine and in rotating order."""
    import curves
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from curve_stats import audit,means
    arms = {name:[220] for name in ("dec24","cascade",BLIND)}
    seeds = list(plan("paired",arms))[:16]
    path = DATA/"timing.jsonl"
    if measure:
        scl.install()
        _,codes = curves.release(["dec24","cascade"])
        with path.open("x") as stream:
            for s in seeds:
                for name,db in schedule(arms,s):
                    if name==BLIND:
                        row, = block((s,(250,{BLIND:[db]},s)))
                    else:
                        with TemporaryDirectory() as tmp:
                            curves.worker(Path(tmp),[name],codes,s,250,[db])
                            source = curves.filename(Path(tmp),name,s,codes[name],[db])
                            row, = curves.read(source,name,s,250,codes[name],[db])
                            row["bank_seed"] = s
                    verify(row)
                    print(json.dumps(row,allow_nan=False),file=stream,flush=True)
    with path.open() as stream:
        table = audit(map(json.loads,stream),arms,dict.fromkeys(seeds,250))
    for name in arms:
        x = means(seeds,table,name,[220])[:,0,:]
        print(name,len(x),"mean, p95, maximum s, setup s, mean calls 128/512/4096",
              np.round([x[:,11].mean(),np.quantile(x[:,11],.95),x[:,11].max(),x[:,16].mean(),*x[:,12:15].mean(0)],3))


def follow(rows):
    from curve_stats import truth
    from evidence import paired_ci
    baseline = []
    for r in rows:
        if r["arm"]!=DIVERSE or not 0<=r["extra_seconds"]<=r["seconds"]:
            raise ValueError("Expected the whole timed diversity receiver")
        old = dict(r,arm=BLIND,action=r["entry"],seconds=r["seconds"]-r["extra_seconds"])
        old["final"] = radio.score(truth(r["seed"],r["k"])[0],dict(r["entry"]))
        if r["action"]!=r["entry"] and (r["alternative"]!=r["action"] or r["final"]["length"]<=old["final"]["length"]):
            raise ValueError("Invalid change")
        baseline.append(old)
    summarize(baseline)
    for k,db in sorted({(r["k"],r["db"]) for r in rows}):
        group = [(r,s) for r,s in zip(rows,baseline) if (r["k"],r["db"])==(k,db)]
        x,y = [np.stack([verify(r[i]) for r in group]) for i in (0,1)]
        d = 100*(x-y)[:,[0,1,4]]
        count = sum("shift" in r for r,_ in group)
        changed = sum(r["action"]!=s["action"] for r,s in group)
        print(k,db,"tried, changed, misses helped/hurt, severe before/after",count,changed,
              int(sum(d[:,0]<0)),int(sum(d[:,0]>0)),*(int(v[:,4].sum()) for v in (y,x)))
        print("  miss, false, severe pp delta and 95%",np.round(d.mean(0),4),np.round(paired_ci(d),4))
        print("  p95 and max seconds before/after",np.round([np.quantile(v[:,11],[.95,1]) for v in (y,x)],3))
        print("  mean/p95 ratios",np.round([x[:,11].mean()/y[:,11].mean(),
                                            np.quantile(x[:,11],.95)/np.quantile(y[:,11],.95)],3))
        for r,s in group:
            if "shift" in r:
                print("   ",r["seed"],"shift%, extra s",np.round([100*r["shift"],r["extra_seconds"]],2),
                      "before/after",*((q["final"]["miss"],q["final"]["false"]) for q in (s,r)))


def combined():
    from evidence import load_panel
    arms = [BLIND,CAL]
    for panel,tag in (("repeat","final"),("confirm","hold")):
        rows = saved(panel,tag,arms)
        summarize(rows)
        compare(rows,BLIND)
    rows = saved("repeat","final",arms)+saved("confirm","hold",arms)
    print("Pooled independent confirmation")
    summarize(rows)
    compare(rows,BLIND)
    print("Earlier frames, matched development comparisons")
    rows = saved("range","match")
    for name in ("familiar","locked","legacy"):
        rows.extend(load_panel("range",name)[1])
    summarize(rows)
    compare(rows,BLIND)


def composition():
    """Rebuild only the observed pilot vector and data norm. Descriptive, outside the decoder."""
    from curve_stats import truth
    from scipy.special import stdtrit
    m = stable.geometry(5201900,"shelf")
    site = m.positions[:,0]
    strong = m.count==m.count.min()
    share = strong[site].mean()
    t = m.count*(strong-share)
    d = m.n-len(t)
    rows = saved("repeat","final",[BLIND,CAL])+saved("confirm","hold",[BLIND,CAL])
    for k in (250,300,320):
        stats = []
        for r in rows:
            if r["k"]!=k or r["arm"]!=BLIND:
                continue
            s = r["seed"]
            labels,_ = truth(s,k)
            # Replay the simulator to recover the pilot vector. Only pilot noise and prefix indices are needed.
            v = 1/(200*10**(r["db"]/1000))
            u = np.random.default_rng([46102,s]).standard_normal(len(t))*np.sqrt(v)
            indices = [w>>m.b for w in labels]
            np.add.at(u,site[indices],m.amplitudes[indices,0])
            np.testing.assert_allclose(u@m.count,r["initial"],rtol=1.e-13)
            if r["clipped"]:
                raise ValueError("Need the raw variance to reconstruct the data norm")
            data_norm2 = d*r["relative"]*v + u@m.meter
            upper = u@t+stdtrit(d,.99)*np.linalg.norm(t)*np.sqrt(data_norm2/d)
            actual = strong[site[indices]].sum()-share*k
            stats.append([upper<0,actual>upper,r["final"]["miss"]/k,r["final"]["false"],r["retry"]])
        a = np.array(stats)
        for flag in (0,1):
            g = a[a[:,0]==flag]
            print(k,"flag",flag,"n, undercoverage, mean miss%, severe, retries",len(g),int(g[:,1].sum()),
                  round(100*g[:,2].mean(),3) if len(g) else None,int((g[:,2]>=.5).sum()),int(g[:,4].sum()))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panel")
    p.add_argument("tag")
    p.add_argument("arms",nargs="+")
    p.add_argument("--workers",type=int)
    p.add_argument("--audit",action="store_true")
    args = p.parse_args()
    path = DATA/f"{args.panel}-{args.tag}.jsonl"
    jobs = plan(args.panel,args.arms)
    if args.workers:
        measure(path,jobs,args.workers)
    rows = read(path,jobs)
    summarize(rows)
    if args.audit:
        if args.panel in ("paired","fresh"):
            from evidence import load_panel, print_curve
            if args.panel=="paired":
                from pbs import prior
                rows.extend(prior(list(jobs)))
                rows.extend(load_panel("paired","locked")[1])
            print_curve(rows,list(jobs),args.arms[0],args.arms[1] if len(args.arms)>1 else None)
        elif args.panel=="follow" and args.arms==[DIVERSE]:
            follow(rows)
        elif args.panel=="pairs" or args.arms==["shelf.robust.blind"]:
            pair_report(rows)
        else:
            compare(rows,args.arms[0])
