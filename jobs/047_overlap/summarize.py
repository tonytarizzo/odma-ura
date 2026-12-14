"""Audit the full paired study. Usage: uv run python jobs/047_overlap/summarize.py [panel ...]"""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study import MIX, OUT, radio

PANELS = {
    "scout": (4700101, 2, [2.5], dict(geometry="original independent affine bundled", split="split", gram="aligned complement",
                                   late="original/late original/late_mix original/moments original/mix",
                                   combined="independent/late_mix", refine="original/soft original/refined original/guard")),
    "repeat": (4700201, 4, [2.5], dict(repeat="original original/base6 original/guard6 independent/guard6")),
    "oracle": (4700201, 4, [2.5], dict(oracle="original/oracle")),
    "grid": (4700301, 4, [2.4, 2.6, 2.7], dict(grid="original/base6 original/guard6 independent/base6 original/base12")),
}


def audit(name):
    start, shards, dbs, groups = PANELS[name]
    records = {}
    for group, arms in groups.items():
        for i in range(shards):
            loads = [250, 249+2*(i % 2), 250, 250, 200, 250, 250, 250] if name == "grid" else MIX
            schedule = dict(enumerate(loads, start+8*i))
            remaining = set(product(schedule, dbs, arms.split()))
            with (OUT/f"{group}{i}.jsonl").open() as stream:
                for r in map(json.loads, stream):
                    seed, db, arm = key = r["seed"], r["db"], r["arm"]
                    remaining.remove(key)
                    k = schedule[seed]
                    assert key not in records and r["k"] == k and 0 < r["seconds"]+r["setup"] < np.inf
                    slack = 12 if arm.endswith("12") else 6 if arm.endswith("6") else 0
                    assert r["budget"] == min(320, r["estimate"]+slack)
                    bits = np.random.default_rng([46101, seed]).integers(2, size=(k, 100), dtype=np.uint8)
                    labels = [radio.integer(x) for x in bits]
                    action = dict(r["action"])
                    assert sorted(action.items()) == list(map(tuple, r["action"]))
                    assert radio.score(labels, action) == r["final"]
                    assert r["first"]["length"] == r["rounds"][0] and r["native"]["length"] == sum(r["rounds"])
                    r["sent"] = np.bincount(radio.GROUP[[x >> 86 for x in labels]], minlength=3)
                    records[key] = r
            assert not remaining
    return records


def group(rows):
    def stats(r):
        s, k, e = r["final"], r["k"], r["estimate"]-r["k"]
        return [100*s["miss"]/k, 100*s["false"]/max(1, s["length"]), r["seconds"]+r["setup"],
                k-r["first"]["miss"], r["clean"], r["weak"], r["native"]["miss"], s["miss"],
                s["membership"], s["false"], e, abs(e), e == 0, 2*s["miss"] >= k, r["calls"]["128"]]
    return np.array([stats(r) for r in rows])


def paired(left, right):
    delta = left-right
    rng = np.random.default_rng(47001)
    means = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
    return np.array([delta.mean(0), *np.quantile(means, [.025, .975], axis=0)]).T


def crossing_check(table):
    """Paired grid envelopes for best fixed control versus guard. Never fill an open endpoint."""
    grid = np.asarray(PANELS["grid"][2])
    arms = PANELS["grid"][3]["grid"].split()
    seeds = sorted({s for (s, _, _), row in table.items() if row["k"] == 250})
    data = np.array([[group([table[s, db, a] for s in seeds])[:, :2] for db in grid] for a in arms])
    samples = np.random.default_rng(47001).integers(len(seeds), size=(10000, len(seeds)))
    losses = data[:, :, samples, :].mean(3)
    passed = (losses <= [5., 2.]).all(-1)
    first = len(grid)-np.logical_and.accumulate(passed[:, ::-1], axis=1).sum(1)
    candidate = arms.index("original/guard6")
    base = np.delete(first, candidate, axis=0).min(0)
    new = first[candidate]
    lo, hi = np.r_[-np.inf, grid], np.r_[grid, np.inf]
    lower, upper = lo[base]-hi[new], hi[base]-lo[new]
    print("Grid, persistent pass counts by first energy then open, control and candidate:",
          np.bincount(base, minlength=4), np.bincount(new, minlength=4))
    print("Paired gain interval, dB, grid-aware:",
          np.quantile(lower, .025, method="lower"), np.quantile(upper, .975, method="higher"))


def summary(name):
    table = audit(name)
    print(name, len(table), "actions verified")
    if name == "grid":
        crossing_check(table)
    print("arm N miss% false% mean_s p95_s first clean weak native_miss miss membership false bias MAE exact severe SCL128",
          "class_misses class_sent")
    for db in PANELS[name][2]:
        for k in ([None] if name == "scout" else sorted(set(r["k"] for r in table.values()))):
            print("db", db, "K", k if k else "249–251")
            results = {}
            for arm in sorted({a for _, _, a in table}):
                rows = [table[key] for key in sorted(table) if key[1:] == (db, arm) and (k is None or table[key]["k"] == k)]
                data = group(rows)
                results[arm] = data
                avg = np.insert(data.mean(0), 3, np.quantile(data[:, 2], .95))
                print(arm, len(rows), *(f"{v:.3f}" for v in avg),
                      np.sum([r["final"]["by_class"] for r in rows], axis=0), np.sum([r["sent"] for r in rows], axis=0))
            if "original/guard6" in results and k == 250:
                for ctrl, a in results.items():
                    if ctrl == "original/guard6":
                        continue
                    b = results["original/guard6"]
                    print(ctrl, "minus original/guard6, miss & false pp [mean,lo,hi]", paired(a[:, :2], b[:, :2]).round(4),
                          "lower miss count in guard", (a[:, 0] > b[:, 0]).sum())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    for panel in sys.argv[1:] or PANELS:
        summary(panel)
