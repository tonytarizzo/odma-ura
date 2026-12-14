"""Local blind comparisons. The evaluator alone knows the active count and seeds."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

from receiver import OUT, paired, radio, scl, waveforms
from layout import geometry
import campaign
from curve_stats import audit, verify

FIXED = "unaware.matched+cascade"
CONTROLS = [campaign.DEC, campaign.OLD, campaign.NEW, FIXED]
CURVE = {campaign.DEC: [250, 265, 275, 285, 300], campaign.OLD: [225, 235, 245, 255, 270],
         campaign.NEW: [195, 205, 215, 225, 240, 250], FIXED: [180, 205, 215, 225, 235, 250]}


def schedule(panel, names):
    if panel == "dev":
        loads = [250, 300, 320]*8
        grid = {k: dict.fromkeys(names, [campaign.STRESS[k]]) for k in set(loads)}
        return campaign.exercise(5100101, loads, grid)
    if panel == "curve":
        loads = [250, 250, 249, 250, 250, 250, 251, 250, 250, 250]*2
        main = {n: CURVE.get(n, [180, 195, 205, 215, 225, 235, 250]) for n in names}
        side = dict.fromkeys(names, [220])
        return campaign.exercise(5101001, loads, {250: main, 249: side, 251: side})
    if panel in ("range", "repeat"):
        loads = [225, 250, 275, 300, 320]*8
        grid = {k: dict.fromkeys(names, [campaign.STRESS[k]]) for k in set(loads)}
        if panel == "range":
            return campaign.exercise(5102001, loads, grid)
        return campaign.exercise(5103001, loads, grid, fixed=5103999)
    if panel == "sparse":
        loads = [0, 1, 2, 4, 10]*10+[50, 100, 150, 200]*4
        return campaign.exercise(5104001, loads, dict.fromkeys(loads, dict.fromkeys(names, [220])))
    raise ValueError(panel)


def evaluate(model, setup, seed, k, name, db, bank_seed):
    from receiver import run
    obs, labels = radio.transmit(model, 0, seed, k, db/100)
    start = perf_counter()
    counts, meta = run(obs, method=name.partition(".")[2])
    row = dict(seed=seed, k=k, bank_seed=bank_seed, db=db, arm=name, setup=setup, seconds=perf_counter()-start,
               action=sorted(counts.items()), final=radio.score(labels, counts), **meta)
    verify(row)
    return row


def block(task):
    seed, k, profile, arms, bank_seed = task
    if all(name in CONTROLS for name in arms):
        return campaign.study.block(task)
    start = perf_counter()
    model = geometry(bank_seed, profile)
    setup = perf_counter()-start
    waveforms.check(model)
    return [evaluate(model, setup, seed, k, name, db, bank_seed) for name, db in paired.schedule(arms, seed)]


def measure(path, plan, workers):
    with path.open("x") as stream, ProcessPoolExecutor(workers, initializer=scl.install) as pool:
        for rows in pool.map(block, campaign.tasks(plan)):
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def read(path, plan):
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    if any(plan[r["seed"]][2] != r["bank_seed"] for r in rows):
        raise ValueError("Public dictionary mismatch")
    for k, seeds, grid in campaign.by_load(plan):
        audit((r for r in rows if r["k"] == k), grid, seeds)
    return rows


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panel")
    p.add_argument("label")
    p.add_argument("arms", nargs="*", default=CONTROLS)
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    planned = schedule(args.panel, args.arms)
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT/f"{args.panel}-{args.label}.jsonl"
    if args.workers:
        measure(file, planned, args.workers)
    print("Verified", len(read(file, planned)), "outputs.")
