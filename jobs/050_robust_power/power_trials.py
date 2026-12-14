"""Measure and audit paired complete receiver decisions. Energy inputs are integer hundredths of a dB."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

import power
from power import OUT, paired, radio, trials, verify, waveforms
from curve_stats import audit, means
from panels import PANELS


def block(task):
    seed, k, profile, arms, *fixed = task
    bank_seed = fixed[0] if fixed else seed
    t0 = perf_counter()
    model = power.geometry(bank_seed, profile)
    bank = model, perf_counter()-t0
    waveforms.check(model)
    rows, parents = [], {}
    for name, db in paired.schedule(arms, seed):
        first = name.partition("+")[0]
        if (first, db) not in parents:
            parents[first, db] = trials.evaluate(bank, seed, k, db, first)
        row = parents[first, db]
        if first != name:
            obs, labels = radio.transmit(model, 0, seed, k, db/100)
            row = trials.branch(obs, labels, row, name)
        verify(row)
        rows.append(dict(row, bank_seed=bank_seed))
    return rows


def measure(path, tasks, workers):
    OUT.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f, ProcessPoolExecutor(workers, initializer=paired.fast_scl.install) as pool:
        for rows in pool.map(block, tasks):
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=f, flush=True)


def development():
    early = [s for s, k in PANELS["primary"][1].items() if k == 250][:16]
    loads = dict.fromkeys(early, 250) | dict(enumerate([275, 300, 320]*8, 4912001))
    return loads, {250: 220, 275: 250, 300: 300, 320: 350}


def dev_tasks(names, loads, dbs):
    for s, k in loads.items():
        arms = {p+".matched"+stage: [dbs[k]] for p in names for stage in ("", "+cascade")}
        yield from trials.jobs(arms, {s: k})


def summary(rows):
    print("K, dB, arm, accepted through 5, miss %, false %, severe count, seconds, p95")
    for k, db, name in sorted({(r["k"], r["db"], r["arm"]) for r in rows}):
        group = [r for r in rows if (r["k"], r["db"], r["arm"]) == (k, db, name)]
        sample = np.stack([verify(r) for r in group])
        initial = np.mean([sum(r.get("rounds", [])[:5]) for r in group])
        print(k, db, name, len(group), np.round([initial, 100*sample[:, 0].mean(), 100*sample[:, 1].mean(),
                                               sample[:, 4].sum(), sample[:, 11].mean(), np.quantile(sample[:, 11], .95)], 4))


def dev(name, profiles, workers):
    loads, dbs = development()
    path = OUT/f"{name}.jsonl"
    if workers:
        measure(path, dev_tasks(profiles, loads, dbs), workers)
    with path.open() as f:
        rows = list(map(json.loads, f))
    for k, db in dbs.items():
        arms = {p+".matched"+stage: [db] for p in profiles for stage in ("", "+cascade")}
        audit((r for r in rows if r["k"] == k), arms, {s: k for s, a in loads.items() if a == k})
    summary(rows)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("panel")
    parser.add_argument("profiles", nargs="+")
    parser.add_argument("--workers", type=int, default=0, help="0 reads a completed panel")
    args = parser.parse_args()
    dev(args.panel, args.profiles, args.workers)
