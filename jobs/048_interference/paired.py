"""Paired B100 trials. Only the labeled DEC-38 and paper reconstruction diagnostics receive the true load."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import signal
import sys
from time import perf_counter, time

import numpy as np

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
OUT = ROOT/"results/dec48_interference"
sys.path[:0] = [str(JOB), str(JOB.parent/"047_overlap"), str(JOB.parent/"046_unknown_load")]
from reference import fast_scl, margin46, radio, scan45, sparse
import design
import search

BASE = ("known", "dec6", "dec12")
MAIN = dict.fromkeys(BASE, tuple(range(250, 281, 5)))
MAIN["guard"] = tuple(range(235, 266, 5))
LOWER = dict.fromkeys(BASE, tuple(range(220, 246, 5)))
LOWER["guard"] = (215, 220, 225, 230)
LOWER["joint"] = (210, 215, 220)
FINAL = {"joint": tuple(range(225, 266, 5))}
MECHANISM = dict.fromkeys(("structure", "occupancy_model", "joint_sign"), (240,))
REPEAT = dict.fromkeys((*BASE, "dec24"), tuple(range(257, 278, 5)))
REPEAT.update(guard=tuple(range(237, 258, 5)), joint=tuple(range(232, 253, 5)))
NEARBY = ([250]*3+[249]+[250]*6+[251]+[250]*3)*4
MID = dict.fromkeys(BASE, (267, 272))
MID.update(guard=(247, 252), joint=(242, 247))
STRESS = {"dec24": MAIN["known"]}
EXTRA = dict.fromkeys((*BASE, "dec24"), (252,))
EXTRA.update(guard=(232,), joint=(257,))


def receiver(obs, name):
    if name == "regions":
        return margin46(obs)
    if not sparse.route(obs):
        return scan45(obs)
    if name in ("dec6", "dec12", "dec24"):
        return radio.run(obs, fitted=True, slack=int(name[3:]))
    if name in ("guard", "refined", "soft", "late_mix", "late"):
        return search.run(obs, method=name, slack=6)
    if name == "maxent":
        from structure import run
        return run(obs, slack=6, maximum=True)
    if name.startswith("joint"):
        from feedback import run
        return run(obs, method=name, slack=6)
    if name == "double":
        from mixture import run
        return run(obs, method=name, slack=6)
    return import_module(name).run(obs, slack=6)


def make_bank(seed, regions=False):
    start = perf_counter()
    model = design.geometry(seed, "regions") if regions else radio.geometry(seed, 0)
    return model, perf_counter()-start


def evaluate(bank, seed, k, centidb, name):
    model, setup = bank
    obs, labels = radio.transmit(model, 3 if name == "regions" else 0, seed, k, centidb/100)
    if name == "oz":
        from tin_control import shortlist_native
        imag = np.random.default_rng([390274, seed, 0]).standard_normal(model.n)*np.sqrt(obs.noise_var)
    start = perf_counter()
    if name == "known":
        action, meta = radio.decode(obs, k) if k else (Counter(), dict(calls={}))
        meta["estimate"] = k
    elif name == "oz":
        action, info = shortlist_native(radio.project(obs, k), imag) if k else (Counter(), dict(calls=0))
        meta = dict(estimate=k, budget=k, calls={128: info["calls"]})
    else:
        action, meta = receiver(obs, name)
    seconds = perf_counter()-start
    stats = dict(seed=seed, k=k, db=centidb, arm=name, seconds=seconds, setup=setup, estimate=meta["estimate"],
                 budget=meta.get("budget"), calls=meta["calls"], action=sorted(action.items()), final=radio.score(labels, action))
    if "native" in meta:
        stats["native"] = radio.score(labels, meta["native"])
        stats["rounds"] = meta["rounds"]
    return stats


def load_at(j):
    return (250, 250, 249+2*((j//10)%2), 250, 250, 250, 225, 250, 250, 250)[j%10]


def schedule(arms, seed):
    tasks = [(arm, db) for arm, values in arms.items() for db in values]
    return [tasks[i] for i in np.random.default_rng([48010, seed]).permutation(len(tasks))]


def local(args):
    if args.until <= time():
        raise ValueError("Stop time passed")
    signal.alarm(max(1, int(args.until-time())))
    if not 0 <= args.shard < args.workers:
        raise ValueError("Shard outside worker range")
    step = 1
    if args.panel in ("primary", "lower", "finalist", "sparse", "mechanism", "repeat", "mid", "stress", "extra"):
        if args.arms or args.db or args.loads or args.seed:
            raise ValueError("The paired plan is fixed")
        start, loads, arms = 4801001, list(map(load_at, range(120))), MAIN
        if args.panel in ("repeat", "extra"):
            start, loads, arms = 4805001, NEARBY, REPEAT if args.panel == "repeat" else EXTRA
        elif args.panel == "stress":
            arms = STRESS
        elif args.panel == "lower":
            start, loads, arms, step = 4801007, [225]*12, LOWER, 10
        elif args.panel == "finalist":
            arms = FINAL
        elif args.panel == "mechanism":
            loads, arms = loads[:60], MECHANISM
        elif args.panel == "mid":
            arms = MID
        elif args.panel == "sparse":
            start, loads, arms = 4803001, [0, 1, 2, 4, 10]*50, dict.fromkeys(MAIN | FINAL, [250])
    else:
        if not (args.arms and args.db and args.loads and args.seed):
            raise ValueError("Provide arms, energies (integer hundredths of dB), loads and seed")
        start, loads, arms = args.seed, args.loads, dict.fromkeys(args.arms, args.db)
    fast_scl.install()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT/f"{args.panel}-{args.shard}.jsonl"
    with path.open("x") as stream:
        for j in range(args.shard, len(loads), args.workers):
            if args.panel in ("mechanism", "mid", "stress") and loads[j] != 250:
                continue
            seed = start+step*j
            banks = {}
            for name, db in schedule(arms, seed):
                regions = name == "regions"
                if regions not in banks:
                    banks[regions] = make_bank(seed, regions)
                result = evaluate(banks[regions], seed, loads[j], db, name)
                print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            print(seed, len(arms), "arms complete", flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panel")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--db", nargs="+", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--loads", nargs="+", type=int)
    local(p.parse_args())
