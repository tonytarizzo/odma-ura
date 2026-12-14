"""Paired unknown-load panels. The schedule is visible to the evaluator only."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import chain
import json

import numpy as np

import power_trials as study
from power import OUT, trials
from curve_stats import COLUMNS, audit, best, compare, crossing, interval, means, resample
from diagnose import class_errors

DEC, OLD = "base.dec24", "base.matched"
ORIGINAL, NEW = "original.matched+cascade", "new.matched+cascade"
REFERENCE = [DEC, OLD, ORIGINAL, NEW]
STRESS = {225: 190, 249: 220, 250: 220, 251: 220, 275: 250, 300: 300, 320: 350}


def arms(profiles, both=True):
    return [p+".matched"+tail for p in profiles for tail in (("", "+cascade") if both else ("+cascade",))]


def exercise(start, sequence, grids, fixed=None):
    return {start+i: (k, grids[k], start+i if fixed is None else fixed) for i, k in enumerate(sequence)}


def plan(panel, profiles):
    tested = arms(profiles)
    if panel == "cross":
        names = ["original.dec24", "unaware.dec24", "exact.dec24", "exact_random.matched+cascade"]
        return {s: (k, dict.fromkeys(names, grid[NEW]), b) for s, (k, grid, b) in plan("fresh", []).items()}
    if panel == "common":
        return {s: (k, dict.fromkeys(tested, grid[NEW]), b) for s, (k, grid, b) in plan("information", []).items()}
    if panel == "information":
        loads = [200, 225, 250, 275, 300, 320]*10
        grids = {}
        for k in set(loads):
            db = 180 if k == 200 else STRESS[k]
            names = [*REFERENCE, *tested, *arms([f"oracle_{k}_{db}"], both=False)]
            grids[k] = dict.fromkeys(names, [db])
        return exercise(5007001, loads, grids)
    if panel == "curve":
        # Short local brackets. Leave high-precision curves to the cluster.
        grid = {DEC: [250, 265, 275, 285, 300], OLD: [225, 235, 245, 255, 270],
                NEW: [195, 205, 215, 225, 240, 250], "new.matched+wide": [195, 205, 215, 225, 240, 250],
                ORIGINAL: [205, 215, 225, 235, 250]}
        grid.update(dict.fromkeys(tested, [180, 205, 215, 225, 235, 250]))
        adjacent = dict.fromkeys(grid, [220, 250])
        loads = [250, 250, 249, 250, 250, 250, 250, 251, 250, 250]*2
        return exercise(5011001, loads, {250: grid, 249: adjacent, 251: adjacent})
    if panel == "lattice":
        grid = dict.fromkeys(arms(["minimax", "lattice", "new", "original"]), [250])
        return exercise(5001001, [250]*12, {250: grid})
    if panel == "sparse":
        grid = dict.fromkeys([DEC, OLD, ORIGINAL, NEW, *tested], [220])
        loads = [0, 1, 2, 4, 10]*12+[50, 100, 150, 200]*4
        return exercise(5002001, loads, dict.fromkeys(loads, grid))
    if panel in ("fresh", "repeat", "fixed"):
        grid = {k: dict.fromkeys([*REFERENCE, *tested], [v]) for k, v in STRESS.items()}
        if panel == "fresh":
            return exercise(5003001, [225, 250, 275, 300, 320, 250, 249, 251]*8, grid)
        if panel == "repeat":
            return exercise(5004001, [250, 275, 300, 320]*16, grid)
        return exercise(5005001, [225, 250, 275, 300, 320]*12, grid, fixed=5005999)
    raise ValueError(panel)


def tasks(schedule):
    for seed, (k, grid, bank) in schedule.items():
        for task in trials.jobs(grid, {seed: k}):
            yield (*task, bank)


def by_load(schedule):
    groups = defaultdict(dict)
    for s, (k, grid, bank) in schedule.items():
        groups[k][s] = k
    for k, seeds in sorted(groups.items()):
        grid = schedule[next(iter(seeds))][1]
        if any(schedule[s][1] != grid for s in seeds):
            raise ValueError(f"Inconsistent grids for K={k}")
        yield k, seeds, grid


def measured(records, schedule):
    # All frames at one load. Recompute actions and actual class errors from the source.
    k, seeds, grid = next(by_load(schedule))
    totals = defaultdict(int)
    reported = defaultdict(list)
    def checked():
        for row in records:
            if row["bank_seed"] != schedule[row["seed"]][2]:
                raise ValueError("Wrong public bank")
            if "rescue" in row and not 0 <= row["rescue"]["reported"] <= 320:
                raise ValueError("Reported count out of range")
            key = row["arm"], row["db"]
            totals[key] += class_errors(row)
            reported[key].append(abs(row.get("rescue", {}).get("reported", row["estimate"])-k))
            yield row
    table = audit(checked(), grid, seeds)
    counts = {}
    for key, values in totals.items():
        sent, missed, false = values
        counts[key] = (missed/np.maximum(1, sent), sent, missed, false, np.mean(reported[key]))
    return table, counts


def report(table, counts, k, seeds, grid, lead):
    seeds = list(seeds)
    n = len(seeds)
    print(f"\nK={k}, {n} frames. Miss%, false%, severe%, idle%, count bias & MAE, mean & p95 s, weak%, mean copies missed,")
    print("median missed %, p95 missed %, p95 false %, reported count MAE.")
    lines = {}
    for name, nodes in grid.items():
        values = means(seeds, table, name, nodes)
        for db, block in zip(nodes, values.transpose(1, 0, 2)):
            a = block.mean(0)
            weak = counts[name, db][0][0]
            median, tail = np.quantile(block[:, 0], [.5, .95])
            false_tail = np.quantile(block[:, 1], .95)
            mae = counts[name, db][4]
            print(name, db, np.round([*(100*a[[0, 1, 4, 3]]), *a[[5, 6, 11]], np.quantile(block[:, 11], .95),
                                      100*weak, a[19], 100*median, 100*tail, 100*false_tail, mae], 4))
            stats = dict(zip(COLUMNS, a))
            # These three fields from the common scorer use historical bins. Keep actual class counts instead.
            for field in ("weak", "mid", "strong", "weak_misses", "mid_misses", "strong_misses"):
                del stats[field]
            lines[name, db] = dict(k=k, n=n, name=name, db=db/100, **stats, p95=np.quantile(block[:, 11], .95),
                                   miss_median=median, miss_p95=tail, false_p95=false_tail, report_mae=mae,
                                   classes=[v.tolist() for v in counts[name, db][1:4]])
    if all(len(nodes) >= 2 for nodes in grid.values()):
        targets = [(5, 1), (5, 2), (5, 3), (4, 2), (6, 2)]
        print("Sensitivity to missed %, false %", targets, "in dB. Infinite means an open end of the grid.")
        for name, nodes in grid.items():
            risk = means(seeds, table, name, nodes)[:, :, :2].mean(0, keepdims=True)
            points = [crossing(nodes, risk, np.asarray(pair)/100.)[0, 1] for pair in targets]
            print("sensitivity", name, np.round(points, 4))
        for metric in (False, True):
            draws = resample(seeds, table, grid, membership=metric)
            label = "membership" if metric else "joint"
            controls = [a for a in draws if a != lead]
            for name, array in list(draws.items())+[("best control", best(draws, controls))]:
                c = compare(array, draws[lead])
                print(label, name, "bracket", array[0], "95%", interval(array[1:, 0], array[1:, 2]), "vs", lead,
                      "saving and 95% grid", c["point"], c["grid"])
    elif k and len(grid) > 1:
        w = np.random.default_rng(50017).multinomial(n, np.full(n, 1/n), size=10000)/n
        for name in grid:
            if name == lead or grid[name] != grid[lead]:
                continue
            delta = means(seeds, table, name, grid[name])[:, 0, :2]-means(seeds, table, lead, grid[lead])[:, 0, :2]
            print(name, "less", lead, "miss, false differences [pp] and paired 95%", np.round(100*delta.mean(0), 3),
                  np.round(np.quantile(w@delta*100, [.025, .975], axis=0).ravel(), 3))
    return list(lines.values())


def summarize(records, schedule, lead):
    grouped = defaultdict(list)
    for r in records:
        if r["seed"] not in schedule or r["k"] != schedule[r["seed"]][0]:
            raise ValueError("Unplanned record")
        grouped[r["k"]].append(r)
    for k, seeds, grid in by_load(schedule):
        table, counts = measured(grouped[k], {s: schedule[s] for s in seeds})
        report(table, counts, k, seeds, grid, lead)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("panel")
    parser.add_argument("profiles", nargs="*")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--extend", nargs="+", default=[], help="Prior profiles already measured on this panel")
    args = parser.parse_args()
    panel = args.panel
    extra = bool(args.extend)
    if extra and (panel not in ("curve", "fixed", "fresh", "sparse") or set(args.extend) & set(args.profiles)):
        raise ValueError("Extensions require distinct profiles and a common original grid")
    schedule = plan(panel, [*args.extend, *args.profiles])
    path = OUT/("check-"+panel+("-extra" if extra else "")+".jsonl")
    if args.workers:
        todo = schedule
        if extra:
            todo = {s: (k, {a: grid[a] for a in arms(args.profiles)}, b) for s, (k, grid, b) in schedule.items()}
        study.measure(path, tasks(todo), args.workers)
    with path.open() as f:
        lead = arms(args.profiles or ["minimax"])[1]
        if panel == "cross":
            combined = plan("fresh", ["minimax", "exact", "unaware"])
            for s, (k, grid, _) in schedule.items():
                combined[s][1].update(grid)
            with (OUT/"check-fresh.jsonl").open() as a, (OUT/"check-fresh-extra.jsonl").open() as b:
                summarize(map(json.loads, chain(a, b, f)), combined, "unaware.matched+cascade")
        elif extra:
            with (OUT/f"check-{panel}.jsonl").open() as primary:
                summarize(map(json.loads, chain(primary, f)), schedule, lead)
        else:
            summarize(map(json.loads, f), schedule, lead)
