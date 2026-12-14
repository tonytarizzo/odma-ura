"""Replay the Job 046 sparse panel with DEC-38 controls on both public transmitters."""
from collections import Counter
from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "jobs/046_unknown_load"))
import design
import fast_scl
import radio
import sparse

OUT = ROOT / "results/dec47_overlap/reference.jsonl"
BANK, DB = 4601000, 3.30
LOADS = (0, 1, 2, 4, 10)
FRAMES = {4604001+i: LOADS[i % 5] for i in range(250)}
SCAN45 = chi2.isf(sparse.ALPHA/radio.P, radio.M)


def scan45(obs, *, guarded=False):
    """Job 046 sparse rule adapted to 256 chips. Both heavy receivers use the same energy+6 control."""
    if sparse.route(obs):
        if guarded:
            from search import run
            action, meta = run(obs, method="guard", slack=6)
        else:
            action, meta = radio.run(obs, slack=6, fitted=True)
        return action, dict(meta, heavy=True)
    model, y = obs.model, obs.y.copy()
    sc = copy(model.code)
    sc.list_size = 1
    out, calls = Counter(), Counter()
    for _ in range(16):
        energy = np.square(y)[model.positions].sum(1)/obs.noise_var
        p = int(energy.argmax())
        if energy[p] <= SCAN45:
            break
        indices = model.positions[p]
        llr = 2*model.amplitudes[p]*y[indices]/obs.noise_var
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


def oracle(obs, k):
    if not k:
        return Counter(), dict(estimate=0, idle=True, calls={})
    action, meta = radio.decode(obs, k)
    return action, dict(meta, estimate=k)


def gated(obs):
    return radio.run(obs, fitted=True)


def margin46(obs):
    """Post-hoc control. Only change the heavy DEC-38 budget; charge the repeated light-branch routing test."""
    if sparse.route(obs):
        return radio.run(obs, use_classes=True, slack=6, fitted=True)
    return sparse.run(obs)


ARMS = dict(oracle45=oracle, energy45=gated, scan45=scan45, oracle46=oracle, scalar46=gated, scan46=sparse.run)
MARGIN = dict(scan46=sparse.run, margin46=margin46)


def paired(output, arms):
    fast_scl.install()
    banks, setup = {}, {}
    for slots in (0, 3):
        start = perf_counter()
        banks[slots] = radio.geometry(BANK, 0) if slots == 0 else design.geometry(BANK, "regions")
        setup[slots] = perf_counter()-start
    OUT.parent.mkdir(exist_ok=True)
    with output.open("x") as stream:
        for seed, k in FRAMES.items():
            obs, labels = radio.transmit(banks[0], 0, seed, k, DB)
            pilots, check = radio.transmit(banks[3], 3, seed, k, DB)
            assert labels == check
            for arm in np.roll(list(arms), seed % len(arms)).tolist():
                x = obs if arm.endswith("45") else pilots
                decoder = arms[arm]
                start = perf_counter()
                action, meta = decoder(x, k) if decoder is oracle else decoder(x)
                elapsed = perf_counter()-start
                row = dict(seed=seed, k=k, arm=arm, bank=BANK, db=DB, seconds=elapsed, setup=setup[x.slots],
                           heavy=meta.get("heavy", not meta.get("idle")), estimate=meta["estimate"], calls=meta["calls"],
                           budget=meta.get("budget"), action=sorted(action.items()), **radio.score(labels, action))
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if seed % 25 == 0:
                print(seed, flush=True)


def summarize(output, arms):
    with (sparse.OUT / "sparse.jsonl").open() as stream:
        prior = {r["seed"]: r for r in map(json.loads, stream) if r["arm"] == "scan"}
    rows = {}
    with output.open() as stream:
        for row in map(json.loads, stream):
            seed, k, arm = row["seed"], row["k"], row["arm"]
            assert (seed, arm) not in rows and FRAMES[seed] == k and arm in arms
            assert row["bank"] == BANK and row["db"] == DB and 0 < row["seconds"] < np.inf
            rng = np.random.default_rng([46101, seed])
            labels = [radio.integer(x) for x in rng.integers(2, size=(k, 100), dtype=np.uint8)]
            action = dict(row["action"])
            assert sorted(action.items()) == list(map(tuple, row["action"]))
            for key, value in radio.score(labels, action).items():
                assert value == row[key]
            if arm == "scan46":
                assert all(row[key] == value for key, value in prior[seed].items() if key not in ("arm", "seconds"))
            if arm == "margin46":
                assert row["heavy"] == prior[seed]["heavy"] and row["estimate"] == prior[seed]["estimate"]
                if row["heavy"]:
                    assert row["budget"] == min(radio.MAX_K, row["estimate"]+6)
                else:
                    assert row["action"] == prior[seed]["action"]
            rows[seed, arm] = row
    assert len(rows) == len(arms)*len(FRAMES)
    print("Shared bank setup (s)", {arm: round(rows[min(FRAMES), arm]["setup"], 3) for arm in arms})
    for arm in arms:
        group = [rows[s, arm] for s in FRAMES]
        t = np.array([r["seconds"] for r in group])
        calls = sum((Counter(r["calls"]) for r in group), Counter())
        print(arm, "mixed mean/p95 seconds", np.round([t.mean(), np.quantile(t, .95)], 4), "calls", dict(calls))
    if "margin46" in arms:
        heavy = [rows[s, "scan46"] for s in FRAMES if rows[s, "scan46"]["heavy"]]
        matched = sum(r["miss"] - rows[r["seed"], "margin46"]["miss"] == max(0, r["k"]-r["budget"]) for r in heavy)
        print("Heavy-frame miss reduction equals original budget shortfall", matched, "of", len(heavy))
    else:
        same = sum(rows[s, "oracle45"]["action"] == rows[s, "scan45"]["action"] for s in FRAMES)
        print("Identical oracle45 and scan45 decisions", same, "of", len(FRAMES))
    print("K arm frames miss/sent miss% extra/output meanFalse% nonempty MAE heavy budget_shortfall mean_ms p95_ms")
    for k in LOADS:
        for arm in arms:
            group = [rows[s, arm] for s in FRAMES if FRAMES[s] == k]
            n = len(group)
            miss, extra, length = [sum(r[key] for r in group) for key in ("miss", "false", "length")]
            false = np.mean([r["false"]/max(1, r["length"]) for r in group])
            ms = 1000*np.array([r["seconds"] for r in group])
            print(k, arm, n, f"{miss}/{k*n}", f"{100*miss/(k*n):.2f}" if k else "-", f"{extra}/{length}", f"{100*false:.2f}",
                  sum(r["length"] > 0 for r in group), round(np.mean([abs(r["estimate"]-k) for r in group]), 3),
                  sum(r["heavy"] for r in group), sum(max(0, k-r["budget"]) for r in group if r["heavy"]),
                  round(ms.mean(), 2), round(np.quantile(ms, .95), 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    output, arms = (OUT.with_name("reference_margin.jsonl"), MARGIN) if "--margin" in sys.argv else (OUT, ARMS)
    if "--run" in sys.argv:
        paired(output, arms)
    summarize(output, arms)
