"""Paired DEC-38 controls for the fixed Job 046 observations. Warm bank, separate measured setup."""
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
from readback import FIXED, panel
import design
import fast_scl
import radio

BANK = 4601000


def counts(action):
    return sorted(action.items())


def sample(model, slots, seed, k, known):
    obs, labels = radio.transmit(model, slots, seed, k, 3.3)
    start = perf_counter()
    if known:
        action, meta = radio.decode(obs, k)
        estimate = k
    else:
        action, meta = radio.run(obs)
        estimate = meta["estimate"]
    seconds = perf_counter()-start
    return dict(seed=seed, k=k, known=known, estimate=estimate, seconds=seconds, calls=meta["calls"],
                action=counts(action), fitted=counts(meta["fitted"]), score=radio.score(labels, action))


def generate(name, until):
    if until <= time():
        raise ValueError("Deadline passed")
    signal.alarm(max(1, int(until-time())))
    fast_scl.install()
    OUT.mkdir(exist_ok=True, parents=True)
    slots = 0 if name == "original" else 3
    start = perf_counter()
    model = radio.geometry(BANK, 0) if slots == 0 else design.geometry(BANK, "regions")
    setup = perf_counter()-start
    with (OUT/f"high_{name}.jsonl").open("x") as stream:
        for i, k in enumerate(FIXED[:40]):
            for known in ((False, True) if i%2 else (True, False)):
                row = sample(model, slots, 4603001+i, k, known)
                print(json.dumps(dict(row, setup=setup, name=name), allow_nan=False), file=stream, flush=True)


def summary():
    fixed, _, _, _ = panel("fixed")
    for name in ("original", "regions", "classes"):
        if name == "classes":
            rows = [dict(fixed[4603001+i, 3.3, "regions"], known=False) for i in range(40)]
        else:
            rows = [json.loads(s) for s in (OUT/f"high_{name}.jsonl").read_text().splitlines()]
            assert len(rows) == 80 and all(r["name"] == name for r in rows)
        for known in ([False] if name == "classes" else [True, False]):
            part = [r for r in rows if r["known"] == known]
            assert [r["seed"] for r in part] == list(range(4603001, 4603041))
            for stage in (["action"] if name == "classes" else ["action", "fitted"]):
                metrics = []
                for r, k in zip(part, FIXED[:40], strict=True):
                    assert r["k"] == k and r["seconds"] > 0
                    bits = np.random.default_rng([46101, r["seed"]]).integers(2, size=(k, 100), dtype=np.uint8)
                    assert len(dict(r[stage])) == len(r[stage])
                    score = radio.score([radio.integer(x) for x in bits], dict(r[stage]))
                    if stage == "action":
                        assert score == (r["final"] if name == "classes" else r["score"])
                    if k == 250:
                        metrics.append([score["miss"], score["false"], 100*score["false"]/max(1, score["length"]),
                                        abs(r["estimate"]-k), r["seconds"], r["seconds"]+r["setup"]])
                a = np.array(metrics)
                assert len(a) == 32
                print(name, "oracle" if known else "blind", stage, "counts", a[:, :2].sum(0), "miss/false %, MAE, warm/full s",
                      np.round([a[:, 0].mean()/2.5, *a[:, 2:].mean(0)], 5), "p95 warm/full", np.quantile(a[:, 4:], .95, axis=0))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        summary()
    elif sys.argv[1] in ("original", "regions"):
        generate(sys.argv[1], int(sys.argv[2]))
    else:
        raise ValueError("Choose original or regions, or omit arguments to validate the complete comparison")
