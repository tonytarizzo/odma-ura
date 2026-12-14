"""Paired B100 trials and observation-only DEC-38 variants. One receiver per process."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import signal
import sys
from time import perf_counter, time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/dec47_overlap"
sys.path.insert(0, str(ROOT/"jobs/046_unknown_load"))
import fast_scl
import radio
import placement

MIX = [250, 249, 250, 250, 251, 250, 250, 250]


def geometry(name, seed):
    return radio.geometry(seed, 0) if name == "original" else placement.geometry(seed, name)


def evaluate(obs, labels, alg):
    start = perf_counter()
    extra = 12 if alg.endswith("12") else 6 if alg.endswith("6") else 0
    if extra:
        alg = alg.removesuffix(str(extra))
    if alg == "oracle":
        action, meta = radio.decode(obs, len(labels))
        meta["estimate"] = len(labels)
    elif alg == "base":
        action, meta = radio.run(obs, fitted=True, slack=extra)
    else:
        from search import run
        action, meta = run(obs, method=alg, slack=extra)
    elapsed = perf_counter()-start
    stats = dict(seconds=elapsed, action=sorted(action.items()), final=radio.score(labels, action))
    for key in ("estimate", "budget", "rounds", "calls", "trace"):
        if key in meta:
            stats[key] = meta[key]
    if "native" in meta:
        words = list(meta["native"])
        assert len(words) == sum(meta["rounds"])
        truth = set(labels)
        prefix = words[:next((i for i, word in enumerate(words) if word not in truth), len(words))]
        stats.update(first=radio.score(labels, Counter(words[:meta["rounds"][0]])), native=radio.score(labels, meta["native"]),
                     clean=len(prefix), weak=sum(radio.GROUP[w >> 86].item() == 0 for w in prefix))
    return stats


def main():
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("--arms", nargs="+", required=True, help="geometry or geometry/algorithm")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--loads", nargs="+", type=int, default=MIX)
    p.add_argument("--db", nargs="+", type=float, required=True)
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    if args.until <= time():
        raise ValueError("Deadline passed")
    signal.alarm(max(1, int(args.until-time())))
    fast_scl.install()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/(args.name+".jsonl")).open("x") as f:
        for j, k in enumerate(args.loads):
            seed = args.seed+j
            for db in args.db:
                for arm in np.roll(args.arms, seed % len(args.arms)).tolist():
                    name, _, alg = arm.partition("/")
                    start = perf_counter()
                    model = geometry(name, seed)
                    setup = perf_counter()-start
                    obs, labels = radio.transmit(model, 0, seed, k, db)
                    result = evaluate(obs, labels, alg or "base")
                    row = dict(arm=arm, seed=seed, k=k, db=db, setup=setup, **result)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(seed, db, k, arm, result["final"]["miss"], result["final"]["false"], round(result["seconds"]+setup, 2), flush=True)


if __name__ == "__main__":
    main()
