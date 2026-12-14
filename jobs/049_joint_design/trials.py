"""Fresh paired measurements. Each task builds one public bank and rotates the action order."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

import waveforms
from waveforms import OUT, paired, radio
from curve_stats import verify


def evaluate(bank, seed, k, db, name):
    profile, method = name.split(".")
    model, setup = bank
    obs, labels = radio.transmit(model, 3 if profile == "pilot" else 0, seed, k, db/100)
    start = perf_counter()
    if method == "known":
        action, meta = radio.decode(obs, k) if k else (Counter(), dict(calls={}))
        meta["estimate"] = k
    else:
        action, meta = waveforms.run(obs, method=method)
    seconds = perf_counter()-start
    row = dict(seed=seed, k=k, db=db, arm=name, seconds=seconds, setup=setup, estimate=meta["estimate"],
               budget=meta.get("budget"), calls=meta["calls"], action=sorted(action.items()), final=radio.score(labels, action))
    if "native" in meta:
        row["native"] = radio.score(labels, meta["native"])
        row["rounds"] = meta["rounds"]
    return row


def branch(obs, labels, parent, name):
    """Local fork at an unchanged fitted action. Each branch pays for the complete parent."""
    counts = Counter(dict(parent["action"]))
    stage = name.split("+")[1]
    start = perf_counter()
    action, extra = waveforms.extend(obs, counts, stage)
    elapsed = perf_counter()-start
    calls = Counter({int(key): n for key, n in parent["calls"].items()})
    calls[512] += extra["calls"]
    return dict(parent, arm=name, seconds=parent["seconds"]+elapsed, action=sorted(action.items()),
                calls=dict(calls), final=radio.score(labels, action), rescue=extra)


def block(args):
    seed, k, profile, tasks = args
    start = perf_counter()
    model = waveforms.geometry(seed, profile)
    bank = model, perf_counter()-start
    waveforms.check(model)
    result, parents, shared = [], {}, {}
    for name, db in paired.schedule(tasks, seed):
        first = name.partition("+")[0]
        if (first, db) not in parents:
            parents[first, db] = evaluate(bank, seed, k, db, first)
        row = parents[first, db]
        if name != first:
            alias = name.split("+")[1] in ("wide", "cascade")
            if alias and (first, db) in shared:
                row = dict(shared[first, db], arm=name)
            else:
                obs, labels = radio.transmit(model, 0, seed, k, db/100)
                row = branch(obs, labels, row, name)
                # In these two ranges the release rule is disabled, so the branches are identical.
                excess = row["rescue"].get("excess", 0.)
                if alias and (excess < 6. or excess >= 80.):
                    shared[first, db] = row
        verify(row)
        result.append(row)
    return result


def jobs(arms, loads):
    for seed, k in loads.items():
        profiles = sorted({name.split(".")[0] for name in arms})
        for profile in np.random.default_rng([49010, seed]).permutation(profiles):
            yield seed, k, str(profile), {name: grid for name, grid in arms.items() if name.split(".")[0] == profile}


def measure(panel, arms, loads, workers):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/f"{panel}.jsonl").open("x") as stream, ProcessPoolExecutor(workers, initializer=paired.fast_scl.install) as pool:
        for rows in pool.map(block, jobs(arms, loads)):
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panel")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--db", nargs="+", type=int, default=[240])
    p.add_argument("--start", type=int, default=4900101)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--load", type=int, default=250)
    a = p.parse_args()
    measure(a.panel, dict.fromkeys(a.arms, a.db), dict.fromkeys(range(a.start, a.start+a.count), a.load), a.workers)
