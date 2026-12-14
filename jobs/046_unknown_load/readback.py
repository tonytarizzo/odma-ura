"""Reconstruct the sources and verify complete paired Job 046 panels before computing summaries."""
from argparse import ArgumentParser
from collections import Counter
import json

import numpy as np

import radio
from trial import OUT, DESIGNS, trial

HIGH = [250, 249, 250, 250, 251, 250, 250, 250]
SCOUT = [250, 249, 250, 200, 250, 250, 251, 250, 250, 100, 250, 250]
FIXED = [250, 250, 249, 250, 250, 250, 250, 200, 250, 250, 250, 250, 251, 250, 250, 250, 250, 200, 250, 250]*20
PANELS = {
    'scoutA': (1, 4600001, SCOUT, ('energy', 'one', 'three'), [2.7]),
    'scoutB': (1, 4600021, [250, 251, 250, 250, 200, 250, 249, 250, 250, 250, 100, 250], ('energy', 'margin', 'known'), [2.7]),
    'scoutC': (1, 4600001, SCOUT, ('classes', 'oracle'), [2.7]),
    'repeat': (3, 4600101, HIGH*3, ('energy', 'margin', 'one', 'three', 'classes'), [2.5, 2.7]),
    'shape': (1, 4600201, HIGH*2, DESIGNS, [2.7]),
    'fixed': (4, 4603001, FIXED, ('regions',), [3.3]),
}


def panel(name):
    shards, start, loads, arms, dbs = PANELS[name]
    rows = {}
    for j in range(shards):
        stem = name if name.startswith("scout") else f"{name}{j}"
        with (OUT / f"{stem}.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                seed, db, arm, k = (r[f] for f in ("seed", "db", "arm", "k"))
                assert (seed, db, arm) not in rows and r["fast"] and not r.get("variance_recoveries", 0)
                assert r.get("dictionary", seed) == (4601000 if name == 'fixed' else seed)
                assert r.get("use_fit", False) == (name == 'fixed') and r["seconds"] > 0 and r["setup"] > 0
                rng = np.random.default_rng([46101, seed])
                labels = [radio.integer(v) for v in rng.integers(2, size=(k, 100), dtype=np.uint8)]
                truth = np.bincount([int(radio.GROUP[w >> 86]) for w in labels], minlength=3)
                assert truth.tolist() == r["sent"]
                assert len(r["action"]) == len(dict(r["action"])) and k == loads[seed-start]
                assert radio.score(labels, dict(r["action"])) == r["final"]
                if name == 'fixed':
                    assert r["fitted"] == r["final"]
                rows[seed, db, arm] = r
    seeds = range(start, start+len(loads))
    assert set(rows) == {(s, d, a) for s in seeds for d in dbs for a in arms}
    return rows, seeds, arms, dbs


def upper(x, alpha=.025, b=.99):
    return -np.expm1((np.log(alpha) + np.log1p(-b*x).sum()) / len(x))/b


def summarize(name, replay=False):
    rows, seeds, arms, dbs = panel(name)
    if replay:
        r = next(iter(rows.values()))
        new = trial(r["seed"], r["k"], r["db"], r["arm"], r.get("dictionary"), r.get("use_fit", False))
        for key in ("action", "estimate", "raw", "budget", "calls", "native", "rounds", "fitted", "final"):
            assert json.loads(json.dumps(new[key])) == r[key], key
        print("Reference replay matched", r["seed"], r["db"], r["arm"])
    rng = np.random.default_rng(460650)
    for db in dbs:
        for k in ([250, 200, 249, 251] if name == "fixed" else [250, None]):
            selected = [s for s in seeds if rows[s, db, arms[0]]["k"] in ([k] if k else [249, 250, 251])]
            print(name, db, "load", k or "249–251", "frames", len(selected))
            losses = {}
            for arm in arms:
                r = [rows[s, db, arm] for s in selected]
                estimate = np.array([t["estimate"]-t["k"] for t in r])
                costs = np.array([t["setup"]+t["seconds"] for t in r])
                calls = Counter()
                for t in r:
                    calls.update(t["calls"])
                print(arm, "time mean/p95", np.round([costs.mean(), np.quantile(costs, .95)], 3),
                      "count bias/MAE/exact", np.round([estimate.mean(), np.abs(estimate).mean(), (estimate == 0).mean()], 4),
                      "calls", dict(calls))
                for stage in (["final"] if name == "fixed" else ["final", "fitted"]):
                    m = np.array([t[stage]["miss"]/t["k"] for t in r])
                    f = np.array([t[stage]["false"]/max(1, t[stage]["length"]) for t in r])
                    by_class = np.sum([t[stage]["by_class"] for t in r], axis=0)
                    print(stage, "miss/false %", np.round([m.mean()*100, f.mean()*100], 4), "severe", (m>=.5).sum(),
                          "class misses", by_class, "sent", np.sum([t["sent"] for t in r], axis=0),
                          "false copies", sum(t[stage]["false"] for t in r))
                    if name == "fixed" and k == 250:
                        print("simultaneous upper %", np.round([upper(m)*100, upper(f)*100], 5))
                    if stage == "final":
                        losses[arm] = m
            pairs = {"repeat": [("three", "classes"), ("energy", "margin")],
                     "shape": [("uniform", "regions"), ("powers", "regions"), ("uniform", "placement")]}
            for a, b in pairs.get(name, []):
                delta = (losses[a] - losses[b])*100
                boot = rng.choice(delta, (10000, len(delta))).mean(1)
                print(a, "minus", b, "miss pp and paired bootstrap 95%", np.round([delta.mean(), *np.quantile(boot,[.025,.975])], 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Receipt checks require assertions")
    parser = ArgumentParser()
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--replay", action="store_true", help="Repeat the first row with the unaccelerated reference decoder")
    args = parser.parse_args()
    summarize(args.panel, args.replay)
