"""Compare the frozen blind receiver with the 144 archived Job 044 pairs at two fixed energies."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np

from paired import OUT, fast_scl, radio, receiver
import physical
import study
import tin_control

SEEDS = range(1144100, 1144244)
POINTS = (250, 270)
PATH = OUT/"paper-replay.jsonl"


@lru_cache(maxsize=1)
def version():
    return tin_control.version()


def receipts(seed, db):
    row = json.loads(study.path(seed, db).read_text())
    old = json.loads((study.OUT/"tin_confirm"/str(seed)/f"{db}.json").read_text())
    study.check(row, seed, db, version()["receiver_release"])
    if any(row[k] != old[k] for k in ("seed", "db", "hashes")) or any(old[k] != v for k, v in version().items()):
        raise ValueError("Unpaired or changed reconstruction")
    arm = old["arm"]
    if study.summary(row["labels"], arm["action"], radio.GROUP) != arm["metrics"]:
        raise ValueError("Corrupt shortlist result")
    return row, arm["action"]


def replay(seed):
    model = physical.geometry(seed)
    ids = dict(positions=study.digest(model.positions), amplitudes=study.digest(model.amplitudes),
               information=study.digest(model.code.information))
    results = []
    for db in POINTS:
        row, _ = receipts(seed, db)
        frame, imag, labels = physical.frame(model, seed, db/100)
        hashes = dict(ids, real=study.digest(frame.y), imaginary=study.digest(imag))
        if hashes != row["hashes"] or labels != row["labels"]:
            raise ValueError(f"Frame mismatch at {seed} and {db}")
        obs = radio.Observation(model, frame.y, frame.noise_var, 0)
        action, meta = receiver(obs, "joint")
        if study.digest(obs.y) != hashes["real"]:
            raise ValueError("Mutated observation")
        results.append(dict(seed=seed, db=db, hashes=hashes, estimate=meta["estimate"], action=sorted(action.items())))
    return results


def score(labels, pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Repeated action key")
    s = radio.score(labels, dict(pairs))
    return [s["membership"]/250, s["miss"]/250, s["false"]/max(1, s["length"]),
            min(1., max(s["miss"], s["false"])/250), s["length"] > 250]


def summarize():
    with PATH.open() as stream:
        rows = list(map(json.loads, stream))
    saved = {(r["seed"], r["db"]): r for r in rows}
    if len(saved) != len(rows) or set(saved) != {(s, db) for s in SEEDS for db in POINTS}:
        raise ValueError("Expected all archived pairs exactly once")
    n = len(SEEDS)
    weights = np.random.default_rng(48001).multinomial(n, np.full(n, 1/n), size=10000)/n
    for db in POINTS:
        samples = []
        new, lost, extra = Counter(), Counter(), 0
        for seed in SEEDS:
            row, oz = receipts(seed, db)
            r = saved[seed, db]
            if row["hashes"] != r["hashes"] or not 0 <= r["estimate"] <= radio.MAX_K:
                raise ValueError("Invalid replay")
            pairs = [oz, row["arms"]["transfer38"]["action"], r["action"]]
            samples.append([score(row["labels"], a) for a in pairs])
            truth = Counter(row["labels"])
            old, dec, joint = (Counter(dict(a)) & truth for a in pairs)
            new.update(radio.GROUP[w >> 86] for w in (joint-dec).elements())
            lost.update(radio.GROUP[w >> 86] for w in (dec-joint).elements())
            extra += (old-(dec | joint)).total()
        y = np.array(samples)
        print(db/100, "membership, miss, false, capped upper (%) and number over K")
        for i, key in enumerate(("shortlist", "DEC-38", "048")):
            print(key, np.round(100*y[:, i, :4].mean(0), 4), int(y[:, i, 4].sum()))
            if i < 2:
                delta = 100*(y[:, i, 0]-y[:, 2, 0])
                print("Paired membership gain (pp), 95%", np.round(np.r_[delta.mean(), np.quantile(weights@delta, [.025, .975])], 4))
        print("New and lost hits vs DEC-38 by class", [new[i] for i in range(3)], [lost[i] for i in range(3)])
        print("Reconstruction hits absent from both", extra)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--workers", type=int, help="Generate the replay once. Omit for readback only.")
    workers = p.parse_args().workers
    if workers is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        with PATH.open("x") as dest, ProcessPoolExecutor(workers, initializer=fast_scl.install) as pool:
            for batch in pool.map(replay, SEEDS):
                for r in batch:
                    print(json.dumps(r), file=dest, flush=True)
    summarize()
