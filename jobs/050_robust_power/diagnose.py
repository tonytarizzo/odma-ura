"""Class-specific errors and frame trajectories. Truth is used exclusively after decoding."""
from collections import Counter
import json

import numpy as np

import power_trials as study
from power import OUT, powers
from curve_stats import truth, verify


def rows(name):
    with (OUT/f"{name}.jsonl").open() as f:
        yield from map(json.loads, f)


def previous():
    loads, db = study.development()
    aliases = {"base": "original", "bridge": "new", "restore": "restore", "softpeak": "softpeak"}
    for file in ["primary", "corners", "stress", "stress-parts", "power-split"]:
        with (OUT.parent/f"dec49_joint_design/{file}.jsonl").open() as f:
            for r in map(json.loads, f):
                if r["seed"] not in loads or r["db"] != db[r["k"]]:
                    continue
                code, _, method = r["arm"].partition(".")
                code = code.removeprefix("code15_16-")
                if not r["arm"].startswith("code15_16-") or code not in aliases or method != "matched+cascade":
                    continue
                yield dict(r, arm=aliases[code]+"."+method)


def levels(profile):
    if profile in ("softpeak", "restore", "base"):
        return study.waveforms.powers(profile)
    return powers(profile)


def class_errors(r):
    e = levels(r["arm"].split(".")[0])
    count = Counter(truth(r["seed"], r["k"])[0])
    result = Counter(dict(r["action"]))
    classes = np.unique(e, return_inverse=True)[1]
    shift = 100-(len(e).bit_length()-1)
    def by_class(c):
        return np.bincount([classes[w >> shift] for w in c.elements()], minlength=classes.max()+1)
    return np.stack([by_class(c) for c in (count, count-result, result-count)])


def summary(panels):
    loads, db = study.development()
    table = {}
    records = list(previous())
    records.extend(r for panel in panels for r in rows(panel) if r["arm"].endswith("+cascade"))
    for r in records:
        key = r["arm"].split(".")[0], r["seed"]
        if key in table or r["k"] != loads[key[1]] or r["db"] != db[r["k"]]:
            raise ValueError(f"Unmatched {key}")
        verify(r)
        table[key] = r
    print("Profile, missed %, false %, severe count, mean accepted by round 5, missed % by class, sent by class, worst frame")
    for k in db:
        print("K", k, "db x100", db[k])
        for name in sorted({x for x, _ in table}):
            group = [table[name, seed] for seed, load in loads.items() if load == k]
            v = np.stack([verify(r) for r in group])
            accept = [sum(r["rounds"][:5]) for r in group]
            sent, missed, false = np.sum([class_errors(r) for r in group], axis=0)
            worst = group[v[:, 0].argmax()]
            print(name, np.round([*v[:, :2].mean(0)*100, v[:, 4].sum(), np.mean(accept)], 2),
                  np.round(missed*100/sent, 2), sent, worst["seed"], worst["final"]["miss"])


if __name__ == "__main__":
    import sys
    summary(sys.argv[1:])
