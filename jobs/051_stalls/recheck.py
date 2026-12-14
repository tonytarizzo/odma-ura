"""Matched final correction ablation on frozen historical receivers. Reconstruct every public bank and observation."""
from collections import Counter, defaultdict
from time import perf_counter
import json
import sys

import numpy as np

from challenge import extend
from panel import OUT, CONTROLS, radio
from receiver import power, scl
from evidence51 import rows, verify
from curve_stats import audit, compare, resample


def measure(dest):
    grouped = defaultdict(list)
    for kind in ("range", "curve"):
        for r in rows(kind, ["control"]):
            profile = r["arm"].split(".")[0]
            grouped[r["bank_seed"], profile].append(r)
    scl.install()
    with dest.open("x") as stream:
        for (seed, profile), group in grouped.items():
            m = power.geometry(seed, profile)
            for r in group:
                obs, labels = radio.transmit(m, 0, r["seed"], r["k"], r["db"]/100)
                old = Counter(dict(r["action"]))
                start = perf_counter()
                new, calls, review = extend(obs, old, r["calls"], 0)
                extra = perf_counter()-start
                record = dict(r, seconds=r["seconds"]+extra, calls=calls, action=sorted(new.items()), final=radio.score(labels, new),
                              correction=review, extra=extra)
                verify(record)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def analyze(dest):
    from panel import CURVE
    fixed = list(map(json.loads, dest.open()))
    parents = {(r["seed"],r["db"],r["arm"]):r for kind in ("range", "curve") for r in rows(kind, ["control"])}
    assert len(fixed) == len(parents)
    for r in fixed:
        verify(r)
        old = parents.pop((r["seed"],r["db"],r["arm"]))
        assert (old["k"], old["bank_seed"]) == (r["k"], r["bank_seed"])
        test = Counter(dict(old["action"]))
        for w, u in r["correction"]["swaps"]:
            assert test[w] > 0
            test[w] -= 1
            test[u] += 1
        assert sorted((+test).items()) == list(map(tuple, r["action"]))
        r["before"] = old["final"]
    for name in CONTROLS+["total"]:
        g = [r for r in fixed if r["arm"] == name or name == "total"]
        n = np.array([len(r["correction"]["swaps"]) for r in g])
        d = np.array([r["before"]["miss"]-r["final"]["miss"] for r in g])
        print(name, "decisions, flagged, swaps, changed frames, seeds", len(g), sum(r["correction"]["flags"] for r in g),
              n.sum(), (n>0).sum(), len({r["seed"] for r in g if r["correction"]["swaps"]}))
        print("net, frames hurt, swaps minus net, extra s mean & p95", d.sum(), (d<0).sum(), (n-d).sum(),
              np.mean([r["extra"] for r in g]), np.quantile([r["extra"] for r in g], .95))
        for stage in ("before", "final"):
            print(stage, "miss false", sum(r[stage]["miss"] for r in g), sum(r[stage]["false"] for r in g))
    orig = [r for r in rows("curve", ["control"]) if r["k"] == 250]
    seeds = dict.fromkeys(sorted({r["seed"] for r in orig}), 250)
    old = resample(list(seeds), audit(orig, CURVE, seeds), CURVE)
    new = resample(list(seeds), audit([r for r in fixed if r["seed"] in seeds], CURVE, seeds), CURVE)
    for name in old:
        print(name, "point", old[name][0, 1], new[name][0, 1], compare(old[name], new[name]))
        for db in CURVE[name]:
            g = [r for r in fixed if r["seed"] in seeds and r["arm"] == name and r["db"] == db]
            print(db, "swaps", sum(len(r["correction"]["swaps"]) for r in g),
                  [[sum(r[phase][metric] for r in g) for metric in ("miss","false")] for phase in ("before", "final")])


def history():
    from panels import FINAL, PANELS, OUT as prior
    for name in ("primary", "repeat", "lower", "range"):
        grid, seeds = PANELS[name]
        source = [r for r in map(json.loads, (prior/f"{name}.jsonl").open()) if r["arm"] == FINAL]
        audit(source, {FINAL: grid[FINAL]}, seeds)
        packed = defaultdict(list)
        for r in source:
            packed[r["seed"]].append(r)
        for seed, items in packed.items():
            yield name, seed, items


def measure_history(dest):
    scl.install()
    with dest.open("x") as stream:
        for name, seed, items in history():
            m = power.geometry(seed, "new")
            for r in items:
                obs, truth = radio.transmit(m, 0, seed, r["k"], r["db"]/100)
                parent = Counter(dict(r["action"]))
                assert radio.score(truth, parent) == r["final"]
                for budget in ([0, 12] if seed%2 else [12, 0]):
                    start = perf_counter()
                    new, calls, review = extend(obs, parent, r["calls"], budget)
                    extra = perf_counter()-start
                    record = dict(r, arm=f"post{budget}", seconds=r["seconds"]+extra, calls=calls, action=sorted(new.items()),
                                  final=radio.score(truth, new), correction=review, extra=extra, study=name, before=r["final"])
                    verify(record)
                    print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def summary_history(dest):
    from panels import FINAL, PANELS
    data = list(map(json.loads, dest.open()))
    originals = {(r["seed"],r["db"]):r for name, seed, items in history() for r in items}
    assert len(data) == 2*len(originals)
    for r in data:
        old = originals[r["seed"], r["db"]]
        assert old["final"] == r["before"]
        path = Counter(dict(old["action"]))
        for i, j in r["correction"]["swaps"]:
            assert path[i] > 0
            path[i] -= 1
            path[j] += 1
        assert sorted((+path).items()) == list(map(tuple, r["action"]))
    for name in ("primary", "repeat", "lower", "range", None):
        g = [r for r in data if name is None or r["study"] == name]
        for arm in ("post0", "post12"):
            h = [r for r in g if r["arm"] == arm]
            d = np.array([r["before"]["miss"]-r["final"]["miss"] for r in h])
            print(name, arm, len(h), "seeds", len({r["seed"] for r in h}), "net", d.sum(), "negative", (d<0).sum(),
                  "swaps", sum(len(r["correction"]["swaps"]) for r in h), "false before and after",
                  [sum(r[t]["false"] for r in h) for t in ("before", "final")],
                  "extra mean p95 s", np.mean([r["extra"] for r in h]), np.quantile([r["extra"] for r in h], .95))
        if name is None:
            continue
        grid, seeds = PANELS[name]
        arms = dict.fromkeys([FINAL, "post0", "post12"], grid[FINAL])
        parents = [r for (s,_), r in originals.items() if s in seeds]
        table = audit(g+parents, arms, seeds)
        if name in ("primary","repeat"):
            draws = resample([s for s in seeds if seeds[s] == 250], table, arms)
            for n, a in draws.items():
                print(n, a[0], "dB saved", compare(draws[FINAL], a)["grid"])


if __name__ == "__main__":
    archive = "--history" in sys.argv[1:]
    dest = OUT/("history.jsonl" if archive else "recheck.jsonl")
    if "--measure" in sys.argv[1:]:
        (measure_history if archive else measure)(dest)
    (summary_history if archive else analyze)(dest)
