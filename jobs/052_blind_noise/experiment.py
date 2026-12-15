"""Matched blind and calibrated decisions. Only this evaluator sees labels, variance and random seeds."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import perf_counter

import numpy as np

import blind
from blind import Frame, OUT, radio, receiver, scl
from curve_stats import verify, audit
from paired import schedule

BLIND = "slope.balanced.safe.blind"
CAL = BLIND.removesuffix("blind")+"cal"
LEGACY = "base.balanced.safe.blind"
CAP = "capped.balanced.safe.blind"


def plan(panel, arms):
    if panel == "offgrid":
        return {s: (250,dict.fromkeys(arms,[170,260,500,1000,2000]),s) for s in range(5201501,5201507)}
    if panel == "quiet":
        return {s: (250,dict.fromkeys(arms,[210,220]),s) for s in range(5201201,5201217)}
    if panel == "paired":
        from curves import HIGH
        seeds = [s for s, k in HIGH.items() if k == 250][:48]
        grid = dict.fromkeys(arms, [195,200,205,210,215,220,230,245])
        return {s: (250, grid, s) for s in seeds}
    if panel == "fresh":
        grid = dict.fromkeys(arms, [194,202,207,212,217,225,240])
        return {s: (250, grid, s) for s in range(5220001,5220033)}
    if panel == "range":
        cases = [(225,190),(275,250),(300,300),(320,350)]*24
        return {5221001+i: (k,dict.fromkeys(arms,[db]),5221001+i) for i,(k,db) in enumerate(cases)}
    if panel == "sparse":
        loads = [0,1,2,4,10]*4+[50,100,150,200]
        return {5222001+i: (k,dict.fromkeys(arms,[220]),5222991+i//len(loads)) for i,k in enumerate(loads*8)}
    if panel == "guide":
        cases = [(250,210),(300,300),(320,350)]*5
        return {5200901+i: (k, dict.fromkeys(arms, [db]), 5200901+i) for i,(k,db) in enumerate(cases)}
    if panel == "peaks":
        cases = [(250, 210), (300, 300), (250, 210), (320, 350)]*5
        return {5200601+i: (k, dict.fromkeys(arms, [db]), 5200601+i) for i,(k,db) in enumerate(cases)}
    if panel == "screen":
        cases = [(250, 210), (225, 190), (250, 210), (275, 250)]*4
        return {5200301+i: (k, dict.fromkeys(arms, [db]), 5200301+i) for i,(k,db) in enumerate(cases)}
    if panel == "pilot":
        cases = [(250, 210), (300, 300), (225, 190), (320, 350)]*6
        return {5200101+i: (k, dict.fromkeys(arms, [db]), 5200101+i) for i,(k,db) in enumerate(cases)}
    raise ValueError(panel)


def evaluate(model, setup, seed, k, db, bank, name):
    _, design, method, mode = name.split(".")
    obs, labels = radio.transmit(model, 0, seed, k, db/100)
    frame = Frame(model, obs.y)
    if mode == "iq":
        # Additional observation only for the separate complex-channel control.
        imaginary = np.random.default_rng([390274,seed,0]).standard_normal(model.n)*np.sqrt(obs.noise_var)
    start = perf_counter()
    if mode == "cal":
        if design in ("plain", "quiet"):
            action, meta = receiver.run(obs, method=method)
        else:
            action, meta = blind.calibrated(frame, obs.noise_var, method)
    elif mode == "iq" and design == "plain":
        v = float(imaginary@imaginary)/model.n
        action, meta = blind.decode(frame,method,model,obs.y,v,1.,radio.estimate(radio.Observation(model,obs.y,v,0))[0],False)
    elif mode == "blind":
        action, meta = blind.run(frame, method=method)
    else:
        raise ValueError(name)
    elapsed = perf_counter()-start
    row = dict(seed=seed, bank_seed=bank, k=k, db=db, arm=name, setup=setup, seconds=elapsed, calls=meta["calls"],
               estimate=meta["estimate"], budget=meta.get("budget"), reported=meta.get("reported", meta["estimate"]),
               initial=meta.get("initial", meta["estimate"]), relative=meta.get("vhat", obs.noise_var)/obs.noise_var,
               veto=meta.get("veto", False), clipped=meta.get("clipped", False),
               after=meta.get("updated", meta.get("vhat", obs.noise_var))/obs.noise_var,
               action=sorted(action.items()), final=radio.score(labels, action))
    if method == "safe":
        row.update({key:meta[key] for key in ("statistic","retry","changed","swaps")})
    verify(row)
    return row


def block(task):
    seed, (k, arms, bank) = task
    results = []
    for key in dict.fromkeys(tuple(name.split(".")[:2]) for name, _ in schedule(arms, seed)):
        start = perf_counter()
        model = blind.geometry(bank, *key)
        setup = perf_counter()-start
        for name, db in schedule(arms, seed):
            if tuple(name.split(".")[:2]) == key:
                results.append(evaluate(model, setup, seed, k, db, bank, name))
        del model
    return results


def measure(path, jobs, workers):
    OUT.mkdir(exist_ok=True, parents=True)
    with path.open("x") as stream, ProcessPoolExecutor(workers, initializer=scl.install) as pool:
        futures = [pool.submit(block, item) for item in jobs.items()]
        for done in as_completed(futures):
            try:
                for row in done.result():
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            except Exception:
                for future in futures:
                    future.cancel()
                raise


def read(path, jobs):
    with path.open() as f:
        rows = list(map(json.loads, f))
    # Distinct frame samples can test different energies at the same load.
    by_seed = {seed: [] for seed in jobs}
    for r in rows:
        seed = r["seed"]
        if seed not in jobs or r["bank_seed"] != jobs[seed][2]:
            raise ValueError("Unexpected frame or bank")
        by_seed[seed].append(r)
    for seed, (k, arms, _) in jobs.items():
        audit(by_seed[seed], arms, {seed: k})
    return rows


def summarize(rows):
    for k, db, name in sorted({(r["k"],r["db"],r["arm"]) for r in rows}):
        g = [r for r in rows if (r["k"],r["db"],r["arm"]) == (k,db,name)]
        a = np.stack([verify(r) for r in g])
        v = np.array([r["relative"] for r in g])
        print(k, db, name, len(g), "miss false severe %", np.round(a[:, [0,1,4]].mean(0)*100, 3),
              "v bias/MAE %, K MAE, mean/p95 s", np.round([100*(v.mean()-1),100*np.mean(abs(v-1)),
                                                         a[:,6].mean(),a[:,11].mean(),np.quantile(a[:,11],.95)], 3))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panel")
    p.add_argument("label")
    p.add_argument("arms", nargs="+")
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    jobs = plan(args.panel, args.arms)
    path = OUT/f"{args.panel}-{args.label}.jsonl"
    if args.workers:
        measure(path, jobs, args.workers)
    summarize(read(path, jobs))
