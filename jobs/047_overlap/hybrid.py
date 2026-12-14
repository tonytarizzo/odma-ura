"""Complete unknown-load decoder with the Job 046 sparse routing rule on the original Job 045 transmitter."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import BANK, LOADS, OUT, fast_scl, radio, scan45, sparse

PANEL = OUT.with_name("hybrid.jsonl")
FRAMES = {4704001+i: LOADS[i % 5] for i in range(250)}


def run(scenario, *, guarded=True):
    return scan45(scenario, guarded=guarded)


def generate():
    fast_scl.install()
    start = perf_counter()
    model = radio.geometry(BANK, 0)
    setup = perf_counter()-start
    with PANEL.open("x") as stream:
        for seed, k in FRAMES.items():
            obs, labels = radio.transmit(model, 0, seed, k, 2.50)
            for guarded in (bool(seed%2), not bool(seed%2)):
                start = perf_counter()
                action, meta = run(obs, guarded=guarded)
                seconds = perf_counter()-start
                row = dict(seed=seed, k=k, guarded=guarded, estimate=meta["estimate"], heavy=meta["heavy"], seconds=seconds,
                           setup=setup, action=sorted(action.items()), final=radio.score(labels, action))
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def audit():
    with PANEL.open() as stream:
        records = {}
        for row in map(json.loads, stream):
            seed, k, guarded = row["seed"], row["k"], row["guarded"]
            assert (seed, guarded) not in records and k == FRAMES[seed] and row["seconds"] > 0
            bits = np.random.default_rng([46101, seed]).integers(2, size=(k, 100), dtype=np.uint8)
            action = dict(row["action"])
            assert len(action) == len(row["action"])
            assert radio.score([radio.integer(x) for x in bits], action) == row["final"]
            records[seed, guarded] = row
    for seed in FRAMES:
        a, b = (records[seed, flag] for flag in (False, True))
        assert a["heavy"] == b["heavy"] and a["estimate"] == b["estimate"]
        assert a["heavy"] or a["action"] == b["action"]
    print("Bank setup s", a["setup"])
    print("K guarded misses extras false% idle-output% MAE heavy% mean_s p95_s")
    for k in LOADS:
        for flag in (False, True):
            rows = [records[s, flag] for s, load in FRAMES.items() if load == k]
            scores = [r["final"] for r in rows]
            sec = [r["seconds"] for r in rows]
            loss = [[s["miss"], s["false"], 100*s["false"]/max(1,s["length"]), 100*(not k and s["length"] > 0)] for s in scores]
            print(k, flag, *np.sum(loss, 0)[:2], *np.mean(loss, 0)[2:], np.mean([abs(r["estimate"]-k) for r in rows]),
                  100*np.mean([r["heavy"] for r in rows]), np.mean(sec), np.quantile(sec, .95))


def heavy_check():
    from summarize import audit
    for name in ("repeat", "grid"):
        data = audit(name)
        margins = []
        for (_, db, arm), r in data.items():
            if arm not in ("original/base6", "original/guard6"):
                continue
            v = 1/(200*10**(db/10))
            # E = ||y||² - n v = x + q x(x-1) >= x for the unrounded inverse x >= 1.
            margins.append(r["estimate"]-.5 - v*(sparse.threshold(v)-radio.N))
        assert min(margins) > 0
        print(name, "all heavy:", len(margins), "minimum energy clearance", min(margins))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    if "--run" in sys.argv:
        generate()
    audit()
    if "--heavy" in sys.argv:
        heavy_check()
