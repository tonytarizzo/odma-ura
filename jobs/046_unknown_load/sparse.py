"""Blind sparse-activity extension on the three-pilot design. The public tests use known physical noise."""
from collections import Counter
from copy import copy
from functools import lru_cache
from importlib import import_module
import json
from time import perf_counter

import numpy as np
from scipy.stats import chi2, ncx2

import design
import fast_scl
import radio
from trial import OUT

ALPHA = .0001
SCAN = chi2.isf(ALPHA/radio.P, radio.M-1)


@lru_cache
def threshold(noise_var):
    return ncx2.isf(ALPHA, radio.N, design.PEAK/noise_var)


def route(obs):
    return obs.y @ obs.y/obs.noise_var > threshold(obs.noise_var)


def run(scenario):
    obs = scenario
    if obs.slots != 3:
        raise ValueError("Expected the three-position pilot design")
    if route(obs):
        action, meta = radio.run(obs, use_classes=True, fitted=True)
        return action, dict(meta, heavy=True)
    model, y = obs.model, obs.y.copy()
    sc = copy(model.code)
    sc.list_size = 1
    out, calls = Counter(), Counter()
    for _ in range(16):
        energy = np.square(y)[model.positions[:, 1:]].sum(1)/obs.noise_var
        p = int(energy.argmax())
        if energy[p] <= SCAN:
            break
        indices = model.positions[p]
        llr = 2*model.amplitudes[p]*y[indices]/obs.noise_var
        llr[0] = 0.
        for code in (sc, model.code):
            calls[code.list_size] += 1
            payloads, _ = code.decode_list(llr)
            if len(payloads):
                break
        if not len(payloads):
            break
        word = model.word(p, payloads[0])
        out[word] += 1
        y[indices] -= model.symbols(word)[1]
    return out, dict(estimate=out.total(), heavy=False, calls=calls)


def audit(model):
    rows, _, _, _ = import_module("jobs.046_unknown_load.readback").panel("fixed")
    stats, times = [], []
    for (seed, db, _), row in rows.items():
        obs, _ = radio.transmit(model, 3, seed, row["k"], db)
        start = perf_counter()
        assert route(obs)
        times.append(perf_counter()-start)
        stats.append(obs.y @ obs.y/obs.noise_var)
    print("All", len(rows), "routed to frozen path. Smallest statistic, cutoff, mean routing ms:",
          min(stats), threshold(obs.noise_var), 1000*np.mean(times))


def paired(model, output):
    for i in range(250):
        seed, k = 4604001+i, [0, 1, 2, 4, 10][i % 5]
        obs, labels = radio.transmit(model, 3, seed, k, 3.30)
        for arm in (("scan", "frozen") if i % 2 else ("frozen", "scan")):
            start = perf_counter()
            action, meta = run(obs) if arm == "scan" else radio.run(obs, use_classes=True, fitted=True)
            elapsed = perf_counter()-start
            row = dict(seed=seed, k=k, arm=arm, seconds=elapsed, heavy=meta.get("heavy", not meta.get("idle")),
                       estimate=meta["estimate"], calls=meta["calls"], action=sorted(action.items()), **radio.score(labels, action))
            print(json.dumps(row, allow_nan=False), file=output, flush=True)


def summarize():
    rows = {}
    with (OUT/"sparse.jsonl").open() as stream:
        for row in map(json.loads, stream):
            seed, k, arm = row["seed"], row["k"], row["arm"]
            rng = np.random.default_rng([46101, seed])
            labels = [radio.integer(x) for x in rng.integers(2, size=(k, 100), dtype=np.uint8)]
            assert k == [0, 1, 2, 4, 10][(seed-4604001) % 5] and (seed, arm) not in rows
            for key, val in radio.score(labels, dict(row["action"])).items():
                assert row[key] == val
            rows[seed, arm] = row
    assert len(rows) == 500
    for i, k in enumerate((0, 1, 2, 4, 10)):
        for arm in ("frozen", "scan"):
            group = [rows[seed, arm] for seed in range(4604001+i, 4604251, 5)]
            times = [r["seconds"] for r in group]
            print(k, arm, "mean/p95 ms", np.round([np.mean(times)*1000, np.quantile(times, .95)*1000], 2),
                  "miss, false, nonempty, MAE, heavy calls", sum(r["miss"] for r in group),
                  np.mean([r["false"]/max(1, r["length"]) for r in group]), sum(r["length"] > 0 for r in group),
                  np.mean([abs(r["estimate"]-k) for r in group]), sum(r["heavy"] for r in group))


if __name__ == "__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    if sys.argv[1:] == ["--run"]:
        fast_scl.install()
        bank = design.geometry(4601000, "regions")
        variance = 1/(200*10**.33)
        print("Singleton gate loss", ncx2.cdf(radio.IDLE_LIMIT, radio.N, design.solution()[1]/variance) @ design.PCLASS)
        print("Scan cutoff", SCAN)
        audit(bank)
        with (OUT/"sparse.jsonl").open("x") as stream:
            paired(bank, stream)
    summarize()
