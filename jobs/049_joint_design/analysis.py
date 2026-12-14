"""Read-only re-scoring of local whole-frame trials. All grids and loads come from panels.py."""
from argparse import ArgumentParser
import csv
import json

import numpy as np

from panels import ADAPTED, DEC, FINAL, JOINT, NAMES, OLD, OUT, PANELS, RESCUE, SIGNS, WIDE, load
from curve_stats import COLUMNS, audit, best, compare, endpoint, interval, means, resample, verify
from trials import measure, paired

TARGET = OUT/"analysis"
ORDER = (DEC, OLD, RESCUE, ADAPTED, JOINT, WIDE, FINAL)
PAIRS = ((DEC, ADAPTED), (OLD, JOINT), (OLD, RESCUE), (ADAPTED, JOINT), (JOINT, WIDE))
NF = 10000
REFERENCE = {"known": (250, 260, 265, 270, 275, 280), "oz": (250, 270, 300, 315, 325, 335, 350, 370)}


def seeding(panel, k):
    return [seed for seed, load in PANELS[panel][1].items() if load == k]


def describe(a):
    t = a[:, COLUMNS.index("seconds")]
    return np.r_[a.mean(0), np.quantile(t, .95)]


def scores(panel, table):
    arms, loads = PANELS[panel]
    with (TARGET/f"{panel}.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["panel", "load", "frames", "method", "dB", *COLUMNS, "p95_seconds"])
        for k in sorted(set(loads.values())):
            seeds = seeding(panel, k)
            for name, grid in arms.items():
                for db, samples in zip(grid, means(seeds, table, name, grid).transpose(1, 0, 2), strict=True):
                    w.writerow([panel, k, len(seeds), name, db/100, *describe(samples)])


def row(d, samples, grid):
    interval95 = interval(endpoint(d[1:], 0), endpoint(d[1:], 2))
    lo, point, hi = d[0]
    if not np.isfinite(point):
        return [lo, point, hi, *interval95, *([np.nan]*6)]
    j = list(grid).index(round(100*hi))
    false = samples[:, :, 1].mean(0)
    f = np.interp(point, np.array(grid)/100, false)
    cost = samples[:, j, 11]
    return [lo, point, hi, *interval95, 100*f, 100*false[j], cost.mean(), np.quantile(cost, .95),
            samples[:, j, 12].mean(), samples[:, j, 13].mean()]


def paired_change(seeds, table, left, right, db):
    a, b = [means(seeds, table, name, [db])[:, 0] for name in (left, right)]
    n = len(seeds)
    w = np.random.default_rng(48001).multinomial(n, np.full(n, 1/n), size=NF)/n
    change = 100*(a[:, 0]-b[:, 0])
    ci = interval(w@change, w@change)
    print(f"{db} {left} vs {right}", "miss pp, CI, helped, hurt, false pp saved",
          np.round([change.mean(), *ci, (change > 0).sum(), (change < 0).sum(), 100*(a[:, 1]-b[:, 1]).mean()], 4))


def analyze(table, seeds, arms):
    print(len(seeds), "paired frames")
    draws = resample(seeds, table, arms)
    standard = resample(seeds, table, arms, membership=True)
    capped = resample(seeds, table, arms, membership="capped")
    print("Bracket and crossing | linear 95% | false % at crossing and first pass | pass mean, p95 s, lists 128 and 512",
          "| membership, capped | open draws")
    for name in arms:
        samples = means(seeds, table, name, arms[name])
        values = row(draws[name], samples, arms[name])
        print(name, np.round([*values, standard[name][0, 1], capped[name][0, 1]], 5),
              (~np.isfinite(draws[name][1:, 1])).sum())
    print("Contrasts in dB | point | opposite grid endpoints | linear 95% | grid 95% | open draws")
    alt = best(draws, [a for a in arms if a != FINAL])
    refs = {**draws, "best": alt}
    for a, b in [(r, FINAL) for r in refs if r != FINAL] + list(PAIRS):
        if a in refs and b in refs:
            d = compare(refs[a], refs[b])
            print(a, "less", b, np.round([d["point"], *d["bracket"], *d["linear"], *d["grid"], d["censored"]], 5))

    for db in (220, 225, 230, 240, 250):
        names = [name for name in arms if db in arms[name]]
        if len(names) < 2:
            continue
        print(db, "miss, false, severe %, MAE, exact %, mean and p95 seconds, misses, extra copies")
        for name in names:
            a = means(seeds, table, name, [db])[:, 0, :]
            m = describe(a)
            print(name, np.round([*(100*m[[0, 1, 4]]), m[6], 100*m[7], m[11], m[-1], *a[:, 19:21].sum(0)], 4))
        if FINAL in names:
            for ref in names:
                if ref != FINAL:
                    paired_change(seeds, table, ref, FINAL, db)
    return draws


def stages(panel):
    arms, loads = PANELS[panel]
    with (OUT/f"{panel}.jsonl").open() as f:
        rows = {(r["seed"], r["arm"], r["db"]): r for r in map(json.loads, f)}
    for k in (250, 225):
        seeds = seeding(panel, k)
        if not seeds:
            continue
        print("Review: triggered, released, passes, changed words, added 512 calls, extra seconds, max seconds, large residuals")
        for db in arms[FINAL]:
            data = []
            for seed in seeds:
                r, b = rows[seed, FINAL, db], rows[seed, JOINT, db]
                info = r["rescue"]
                data.append([info["calls"] > 0, len(info.get("released", [])), len(info.get("rounds", [])),
                             r["action"] != b["action"], info["calls"], r["seconds"]-b["seconds"], info.get("excess", 0.) >= 80])
            z = np.array(data)
            print(k, db, *z[:, :4].sum(0).astype(int), *z[:, 4:6].mean(0).round(3), round(z[:, 5].max(), 3), int(z[:, 6].sum()))


def development():
    for panel in ("start", "power", "layouts", "codes", "combine", "split", "dev", "screening", "transfer", "upperDev", "lastPower"):
        by_key = {}
        with (OUT/f"{panel}.jsonl").open() as stream:
            for row in map(json.loads, stream):
                by_key.setdefault((row["arm"], row["db"]), []).append(verify(row))
        print(panel, "n, miss %, false %, severe %, worst miss %, mean and p95 seconds")
        for key, z in sorted(by_key.items()):
            a = np.array(z)
            m = describe(a)
            print(*key, len(a), np.round([*(100*m[[0, 1, 4]]), 100*a[:, 0].max(), m[11], m[-1]], 3))


def corners(measure_now):
    grid = (220, 230, 240)
    seeds = seeding("primary", 250)[:32]
    loads = dict.fromkeys(seeds, 250)
    other = ("bridge.matched", "code15_16-base.matched")
    arms = dict.fromkeys((name+stage for name in other for stage in ("", "+cascade")), grid)
    if measure_now:
        measure("corners", arms, loads, 5)
    with (OUT/"corners.jsonl").open() as stream:
        table = audit(map(json.loads, stream), arms, loads)
    table.update(load("primary"))
    for stage in ("", "+cascade"):
        base, power, prefix, both = [a+stage for a in (OLD, *other, JOINT)]
        for db in grid:
            print("Encoder ablation", stage, db)
            matrix = np.stack([means(seeds, table, a, [db])[:, 0] for a in (base, power, prefix, both)])
            print("base, power only, prefix only, both | miss %, false %, severe % and mean s")
            print(np.round(matrix.mean(1)[:, [0, 1, 4, 11]]*[100, 100, 100, 1], 3))
            for left, right in ((base, both), (power, both), (prefix, both)):
                paired_change(seeds, table, left, right, db)


def small_bank(measure_now):
    seeds = seeding("primary", 250)[32:]
    names = ("bridge.matched", "bridge.matched+cascade")
    grid = (200, 210, 215, 220, 225, 230, 235, 240, 250)
    extra, loads = dict.fromkeys(names, grid), dict.fromkeys(seeds, 250)
    if measure_now:
        measure("small-bank", extra, loads, 2)
    with (OUT/"small-bank.jsonl").open() as f:
        table = audit(map(json.loads, f), extra, loads) | load("primary")
    arms = PANELS["primary"][0] | extra
    d = resample(seeds, table, arms)
    for name in (DEC, OLD, JOINT, FINAL, *names):
        sample = means(seeds, table, name, arms[name])
        print(name, np.round(row(d[name], sample, arms[name]), 4))
    for name in names:
        for ref in (DEC, OLD, FINAL):
            print(ref, "less", name, compare(d[ref], d[name]))
        for i, db in enumerate(grid):
            a = describe(means(seeds, table, name, [db])[:, 0])
            print(name, db, np.round(np.r_[a[:2]*100, a[11], a[-1]], 4))


def power_split(measure_now, fresh=False):
    from concurrent.futures import ProcessPoolExecutor
    from trials import block, jobs
    if fresh:
        dbs = {250: 220, 300: 300, 320: 350}
        loads = dict(enumerate([250, 300, 320]*8, 4913001))
        profiles = ("base", "bridge", "balance")
        path = OUT/"balance.jsonl"
    else:
        dbs = {250: 220, 275: 250, 300: 300, 320: 350}
        loads = dict.fromkeys(seeding("primary", 250)[:16], 250) | dict(enumerate([275, 300, 320]*8, 4912001))
        profiles = ("base", "softpeak", "restore", "bridge")
        path = OUT/"power-split.jsonl"
    arms = [f"code15_16-{p}.matched"+stage for p in profiles for stage in ("", "+cascade")]
    if measure_now:
        new = arms if fresh else arms[2:6]
        tasks = (task for s, k in loads.items() for task in jobs(dict.fromkeys(new, [dbs[k]]), {s: k}))
        with path.open("x") as f, ProcessPoolExecutor(5, initializer=paired.fast_scl.install) as pool:
            for records in pool.map(block, tasks):
                for r in records:
                    print(json.dumps(r, allow_nan=False), file=f, flush=True)
    with path.open() as f:
        rows = list(map(json.loads, f))
    for src in (() if fresh else ("primary", "corners", "stress", "stress-parts")):
        with (OUT/f"{src}.jsonl").open() as f:
            rows.extend(r for r in map(json.loads, f) if r["seed"] in loads and r["arm"] in arms and r["db"] == dbs[r["k"]])
    print("users, dB x 100, receiver, accepted by 5, missed %, false %, severe count, seconds")
    for k, db in dbs.items():
        seeds = {s: n for s, n in loads.items() if n == k}
        group = [r for r in rows if r["k"] == k]
        table = audit(group, dict.fromkeys(arms, [db]), seeds)
        for arm in arms:
            first = np.mean([sum(r["rounds"][:5]) for r in group if r["arm"] == arm])
            a = means(list(seeds), table, arm, [db])[:, 0]
            print(k, db, arm, np.round([first, 100*a[:, 0].mean(), 100*a[:, 1].mean(), a[:, 4].sum(), a[:, 11].mean()], 4))


def stress_frame(row):
    from trials import block, branch, radio
    seed, k, db = row["seed"], row["k"], row["db"]
    m = radio.geometry(seed, 0)
    obs, labels = radio.transmit(m, 0, seed, k, db/100)
    assert radio.score(labels, dict(row["action"])) == row["final"]
    rows = [branch(obs, labels, row, RESCUE)]
    del m, obs
    for profile in ("bridge", "code15_16-base"):
        arms = {profile+".matched"+stage: [db] for stage in ("", "+cascade")}
        rows.extend(block((seed, k, profile, arms)))
    return rows


def stress_corners(measure_now):
    from concurrent.futures import ProcessPoolExecutor
    nodes = {275: 250, 300: 300, 320: 350}
    with (OUT/"stress.jsonl").open() as f:
        base = [r for r in map(json.loads, f) if r["db"] == nodes[r["k"]] and r["arm"] in (OLD, JOINT, FINAL)]
    path = OUT/"stress-parts.jsonl"
    if measure_now:
        with path.open("x") as f, ProcessPoolExecutor(4, initializer=paired.fast_scl.install) as pool:
            for rows in pool.map(stress_frame, (r for r in base if r["arm"] == OLD)):
                for row in rows:
                    verify(row)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    with path.open() as f:
        rows = base+list(map(json.loads, f))
    names = [a+stage for stage in ("", "+cascade") for a in (OLD, "bridge.matched", "code15_16-base.matched", JOINT)]
    for k, db in nodes.items():
        loads = {s: n for s, n in enumerate([275, 300, 320]*8, 4912001) if n == k}
        table = audit((r for r in rows if r["k"] == k), dict.fromkeys(names, [db]), loads)
        for name in names:
            sample = means(list(loads), table, name, [db])[:, 0]
            m = sample.mean(0)
            print(k, db, name, np.round([100*m[0], 100*m[1], sample[:, 4].sum(), m[6], m[11]], 4))


def stress(measure_now):
    loads = dict(enumerate([275, 300, 320]*8, 4912001))
    dbs = (250, 300, 350, 400)
    arms = dict.fromkeys((DEC, OLD, JOINT, WIDE, FINAL), dbs)
    if measure_now:
        measure("stress", arms, loads, 5)
    with (OUT/"stress.jsonl").open() as f:
        table = audit(map(json.loads, f), arms, loads)
    print("load, energy, method, miss %, false %, severe count, load MAE and mean s")
    for k in sorted(set(loads.values())):
        seeds = [s for s, load in loads.items() if load == k]
        for db in dbs:
            for name in arms:
                sample = means(seeds, table, name, [db])[:, 0]
                m = sample.mean(0)
                print(k, db, name, np.round([100*m[0], 100*m[1], sample[:, 4].sum(), m[6], m[11]], 4))


def extend_lower(measure_now):
    arms, loads = PANELS["lower"]
    additions = {DEC: (270,), OLD: (250,), JOINT: (160,), FINAL: (160,)}
    if measure_now:
        measure("extended", additions, loads, 4)
    with (OUT/"extended.jsonl").open() as f:
        extra = audit(map(json.loads, f), additions, loads)
    all_nodes = {arm: sorted(grid+additions.get(arm, ())) for arm, grid in arms.items()}
    analyze(load("lower") | extra, list(loads), all_nodes)


def upper_prefix(measure_now):
    seeds = seeding("primary", 250)[:16]
    loads = dict.fromkeys(seeds, 250)
    names = ("code16_16-bridge.matched", "code16_16-bridge.matched+cascade")
    arms = dict.fromkeys(names, (220,))
    if measure_now:
        from trials import block, jobs
        paired.fast_scl.install()
        with (OUT/"prefix16.jsonl").open("x") as f:
            for task in jobs(arms, loads):
                for row in block(task):
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    with (OUT/"prefix16.jsonl").open() as f:
        table = audit(map(json.loads, f), arms, loads) | load("primary")
    print("2.20 dB, miss %, false %, severe %, mean and p95 seconds")
    for name in (OLD, RESCUE, JOINT, FINAL, *names):
        a = describe(means(seeds, table, name, (220,))[:, 0])
        print(name, np.round(np.r_[100*a[[0, 1, 4]], a[11], a[-1]], 4))


def reference():
    """Separate diagnostic. Both historical receivers have access to the true count."""
    paired.fast_scl.install()
    path = OUT/"references.jsonl"
    with path.open("x") as stream:
        for seed in seeding("primary", 250):
            bank = paired.make_bank(seed)
            for name, db in paired.schedule(REFERENCE, seed):
                row = paired.evaluate(bank, seed, 250, db, name)
                verify(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    with path.open() as stream:
        table = audit(map(json.loads, stream), REFERENCE, dict.fromkeys(seeding("primary", 250), 250))
    print("Verified", len(table), "known-count trials")


def paper():
    seeds = seeding("primary", 250)
    with (OUT/"references.jsonl").open() as stream:
        table = audit(map(json.loads, stream), REFERENCE, dict.fromkeys(seeds, 250))
    table.update(load("primary"))
    arms = REFERENCE | PANELS["primary"][0]
    for metric in (True, "capped", False):
        print("Membership", metric)
        d = resample(seeds, table, arms, membership=metric)
        for name in arms:
            print(name, d[name][0], "95%", interval(endpoint(d[name][1:], 0), endpoint(d[name][1:], 2)))
        for ref in REFERENCE:
            print(ref, compare(d[ref], d[FINAL]))
    for db in (250, 270):
        print(db, "miss %, false %, membership %, mean and p95 time")
        for name, grid in arms.items():
            if db in grid:
                a = describe(means(seeds, table, name, [db])[:, 0])
                print(name, np.round([*(100*a[:3]), a[11], a[-1]], 4))


def changes(rows, seeds, left, right, db):
    from collections import Counter
    from curve_stats import truth, radio
    records = []
    for seed in seeds:
        a, b = [Counter(dict(rows[seed, name, db]["action"])) for name in (left, right)]
        labels = Counter(truth(seed, 250)[0])
        new = (b & labels)-(a & labels)
        lost = (a & labels)-(b & labels)
        f, g = a-labels, b-labels
        delta = (new-lost).total()-(lost-new).total()
        bins = [sum(c for w, c in new.items() if radio.GROUP[w >> 86] == j) for j in range(3)]
        records.append([*bins, lost.total(), (g-f).total(), (f-g).total(), delta])
    m = np.array(records)
    print(db, left, "to", right, "added by class, lost, false added, false removed, net", m.sum(0),
          "largest net", m[:, -1].max(), "lowest", m[:, -1].min())


def time_sensitivity(panel, seeds, table):
    from curve_stats import crossing
    refs = PANELS[panel][0]
    boot = np.random.default_rng(49049).integers(len(seeds), size=(NF, len(seeds)))
    costs = {}
    for name in (DEC, OLD, FINAL):
        grid = refs[name]
        a = means(seeds, table, name, grid)
        hi = crossing(grid, a.mean(0, keepdims=True)[:, :, :2])[0, 2]
        j = list(grid).index(round(100*hi))
        extra = (220, 230) if panel == "primary" else (222, 227)
        for db in ([grid[j], *extra] if name == FINAL else [grid[j]]):
            t = a[:, list(grid).index(db), COLUMNS.index("seconds")]
            draws = t[boot]
            duration = np.r_[[[t.mean(), np.quantile(t, .95)]],
                             np.column_stack((draws.mean(1), np.quantile(draws, .95, axis=1)))]
            if name != FINAL:
                costs[name] = duration
                continue
            for ref, baseline in costs.items():
                ratio = duration/baseline
                band = np.quantile(ratio[1:], [.025, .975], axis=0)
                print("Cost sensitivity", panel, db, ref, "mean and p95 (estimate, low, high)",
                      np.round(np.vstack((ratio[0], band)).T, 4).tolist())


def mechanisms(panel):
    from curve_stats import crossing
    seeds = seeding(panel, 250)
    arms = PANELS[panel][0]
    with (OUT/f"{panel}.jsonl").open() as f:
        rows = {(r["seed"], r["arm"], r["db"]): r for r in map(json.loads, f)}
    table = load(panel)
    time_sensitivity(panel, seeds, table)
    print("One-frame deletion range of the energy advantage")
    leave = {}
    for name, grid in arms.items():
        y = means(seeds, table, name, grid)[:, :, :2]
        leave[name] = crossing(grid, (y.sum(0)-y)/(len(seeds)-1))
    for name in arms:
        if name != FINAL:
            v = leave[name][:, 1]-leave[FINAL][:, 1]
            print(name, np.round([v.min(), v.max()], 4))
    db = 220 if panel == "primary" else 222
    for left, right in ((OLD, RESCUE), (RESCUE, FINAL), (JOINT, WIDE), (WIDE, FINAL), (JOINT, FINAL)):
        changes(rows, seeds, left, right, db)
    if panel == "primary":
        for left, right in ((DEC, OLD), (OLD, FINAL), (DEC, FINAL), (ADAPTED, FINAL)):
            changes(rows, seeds, left, right, 250)

    for x in arms[FINAL]:
        a = means(seeds, table, FINAL, [x])[:, 0]
        b = means(seeds, table, JOINT, [x])[:, 0]
        v = a[:, 19]
        print(x, "missed p50, p95, worst and total", np.round([*np.quantile(v, [.5, .95]), v.max(), v.sum()], 2),
              "severe before, after", int(b[:, 4].sum()), int(a[:, 4].sum()), "miss by class", a[:, 21:24].sum(0).astype(int))


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    colors = ["#4f6178", "#bc642e", "#8663a1", "#127da0", "#02624d"]
    labels = ["DEC-38 +24", "048", "048 + review", "New + 048", "New + review"]
    methods = [DEC, OLD, RESCUE, JOINT, FINAL]
    seeds, table, arms = seeding("primary", 250), load("primary"), PANELS["primary"][0]
    plt.rcParams.update({"font.size": 10, "text.color": "#18212b", "axes.labelcolor": "#18212b", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#889cac", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.3), height_ratios=[1.75, 1], sharex=True)
    fig.subplots_adjust(left=.108, bottom=.118, right=.98, top=.886, hspace=.14)
    for i, name in enumerate(methods):
        x = np.array(arms[name])/100
        y = 100*means(seeds, table, name, arms[name]).mean(0)
        for j, ax in enumerate(axes):
            ax.plot(x, y[:, j], color=colors[i], linewidth=2.4 if name == FINAL else 1.65, marker="os^Dv"[i],
                    label=labels[i], ms=5.3, markeredgecolor="white", markeredgewidth=.5)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(FixedLocator([.2, .5, 1, 2, 5, 10, 20, 50, 100]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].minorticks_off()
    axes[1].set_xlabel("Mean $E_b/N_0$ (dB)")
    for j, ax in enumerate(axes):
        ax.set_xlim(1.98, 2.88)
        ax.set_ylabel(["Missed copies (%)", "False outputs (%)"][j])
        ax.grid(axis="y", alpha=.3, linewidth=.7)
        ax.axhline([5, 2][j], color="#243b4f", linewidth=1, ls="--", zorder=1.6)
    axes[1].set_ylim(bottom=0.)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, columnspacing=1.1, fontsize=9.4,
               handletextpad=.45, frameon=False, bbox_to_anchor=(.53, .995))
    fig.savefig(TARGET/"curves.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.7))
    fig.subplots_adjust(left=.265, right=.975, bottom=.18, top=.85)
    ax.axvline(0, color="#5e7082", lw=1)
    ax.axvline(.30, color="#bb6935", lw=1, ls="--")
    refs = [DEC, OLD, RESCUE, ADAPTED, JOINT, WIDE]
    for i, key in enumerate(("primary", "repeat")):
        if i:
            seeds, table, arms = seeding(key, 250), load(key), PANELS[key][0]
        d = resample(seeds, table, arms)
        for j, name in enumerate(refs):
            g = compare(d[name], d[FINAL])
            if not np.isfinite([g["point"], *g["grid"]]).all():
                raise ValueError(f"Open comparison for {key}, {name}. Mark the open ends explicitly.")
            ax.errorbar(g["point"], j-.115+.23*i, xerr=np.abs(np.array(g["grid"])[:, None]-g["point"]),
                        fmt="os"[i], color=("#126882", "#7b628e")[i], capsize=3., elinewidth=1.6, ms=5.8,
                        label=["Primary, 64 frames", "Repeat, 32 frames"][i] if j == 0 else None)
    ax.set_yticks(range(len(refs)), [NAMES[n] for n in refs])
    ax.tick_params(axis="y", length=0, pad=9)
    ax.invert_yaxis()
    ax.set_xlabel("Energy saved by the new waveform with review (dB)")
    ax.grid(axis="x", alpha=.18)
    ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.015), ncol=2, frameon=False)
    fig.savefig(TARGET/"gain.pdf")
    plt.close(fig)


def progress_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    fig.subplots_adjust(left=.093, right=.98, bottom=.19, top=.735, wspace=.14)
    for ax, k, db in zip(axes, (250, 300), (220, 300)):
        seeds = seeding("primary", 250)[:32] if k == 250 else list(range(4912002, 4912025, 3))
        for i, (method, panel) in enumerate((("code15_16-base.matched", "corners" if k == 250 else "stress-parts"),
                                              (JOINT, "primary" if k == 250 else "stress"))):
            with (OUT/f"{panel}.jsonl").open() as f:
                rows = [r for r in map(json.loads, f) if r["seed"] in seeds and r["db"] == db and r["arm"] == method]
            assert len(rows) == len(seeds) == len({r["seed"] for r in rows})
            for r in rows:
                verify(r)
            curves = np.array([np.cumsum([0]+r["rounds"]+[0]*(30-len(r["rounds"]))) for r in rows])
            y = curves.mean(0)
            print("Mean accepted by rounds 1, 5 and 30", k, method, y[[1, 5, 30]])
            ax.plot(100*y/k, lw=2.4, color=["#b26131", "#05617b"][i], label=["Original powers", "New powers"][i])
        ax.set_title(f"{k} users at {db/100:.2f} dB", fontsize=11, weight="bold", color="#18212b", pad=8)
        ax.set(xlabel="Initial search round", xlim=(0, 30), ylim=(0, 103))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Mean accepted / load (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.savefig(TARGET/"progress.pdf")
    plt.close(fig)


def run(panel):
    if panel in ("balance", "read-balance"):
        return power_split(panel == "balance", fresh=True)
    if panel in ("power-split", "read-power-split"):
        return power_split(panel == "power-split")
    if panel == "progress":
        return progress_plot()
    if panel in ("small-bank", "read-small-bank"):
        return small_bank(panel == "small-bank")
    if panel in ("stress-parts", "read-stress-parts"):
        return stress_corners(panel == "stress-parts")
    if panel in ("stress", "read-stress"):
        return stress(panel == "stress")
    if panel in ("extended", "read-extended"):
        return extend_lower(panel == "extended")
    if panel in ("prefix16", "read-prefix16"):
        return upper_prefix(panel == "prefix16")
    if panel == "figures":
        return figures()
    if panel == "mechanisms":
        for name in ("primary", "repeat"):
            mechanisms(name)
        return
    if panel in ("corners", "read-corners"):
        return corners(panel == "corners")
    if panel == "reference":
        return reference()
    if panel == "paper":
        return paper()
    if panel == "development":
        return development()
    if panel == "sign":
        arms = dict(PANELS["primary"][0], **PANELS["sign"][0])
        table = load("primary") | load("sign")
        seeds = seeding("sign", 250)
        d = resample(seeds, table, arms)
        print("Signs-only 32-frame ablation")
        for name in (OLD, SIGNS, FINAL):
            print(name, d[name][0])
        print("Signs only less 048", compare(d[SIGNS], d[OLD]))
        print("Including signs in reselection", compare(best(d, [a for a in d if a != FINAL]), d[FINAL]))
        return
    table = load(panel)
    arms = PANELS[panel][0]
    scores(panel, table)
    if panel not in ("sparse", "range"):
        analyze(table, seeding(panel, 225 if panel == "lower" else 250), arms)
        stages(panel)


if __name__ == "__main__":
    parser = ArgumentParser()
    options = [*PANELS, "development", "reference", "paper", "corners", "read-corners", "mechanisms", "figures",
               "prefix16", "read-prefix16", "extended", "read-extended", "stress", "read-stress", "small-bank", "read-small-bank",
               "stress-parts", "read-stress-parts", "progress", "power-split", "read-power-split", "balance", "read-balance"]
    parser.add_argument("panels", nargs="+", choices=options)
    TARGET.mkdir(exist_ok=True)
    np.set_printoptions(linewidth=180, suppress=True)
    for panel in parser.parse_args().panels:
        print(panel)
        run(panel)
