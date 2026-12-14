"""Reproduce local comparisons. Run after all paired panels have completed."""
import numpy as np

from paired import EXTRA, FINAL, LOWER, MAIN, MECHANISM, MID, NEARBY, OUT, REPEAT, STRESS, load_at
from curve_stats import best, compare, local, means, resample, truth
from curves import LABELS
from plot_curves import write

DEV = {"ablate": "guard soft late_mix refined double", "calibrate": "law occupancy_model", "signs": "structure maxent",
       "joint": "joint_sign joint", "ranked": "joint_rank joint_test", "refine": "joint2 joint12"}


def development():
    loads = list(map(load_at, range(24)))
    seeds = [4800201+i for i, k in enumerate(loads) if k == 250]
    print("Development at 2.40 dB, K250. Columns: miss, false, native (%), mean and p95 s, SCL128, worst miss count")
    for panel, names in DEV.items():
        table = local(panel, dict.fromkeys(names.split(), [240]), 4800201, loads)
        for name in names.split():
            a = means(seeds, table, name, [240])[:, 0]
            m = a.mean(0)
            print(name, np.round([*(100*m[[0, 1, 15]]), m[11], np.quantile(a[:, 11], .95), m[12], 250*a[:, 0].max()], 3))


def compare_panel(table, seeds, arms):
    print("Paired panel", len(seeds), "frames, first seed", seeds[0])
    crossings = resample(seeds, table, arms)
    for candidate in ("guard", *FINAL):
        references = {name: val for name, val in crossings.items() if name not in FINAL}
        references["best"] = best(crossings, ("dec6", "dec12"))
        if "dec24" in crossings:
            references["including +24"] = best(crossings)
        for ref, base in references.items():
            if ref == candidate:
                continue
            diff = compare(base, crossings[candidate])
            print(ref, "less", candidate, {k: np.round(v, 4).tolist() for k, v in diff.items()})
    for name, result in crossings.items():
        x = result[0, 1]
        if np.isfinite(x):
            grid = np.asarray(arms[name])/100
            loss = means(seeds, table, name, arms[name]).mean(0)
            print(name, "at estimate (dB, miss/false %)", np.round([x, *(100*np.interp(x, grid, y) for y in loss.T[:2])], 4))


def common_point(table, seeds, arms, db=250):
    n = len(seeds)
    w = np.random.default_rng(48001).multinomial(n, np.full(n, 1/n), size=10000)/n
    print("Sent by class", np.stack([truth(s, 250)[1] for s in seeds]).sum(0))
    for name in arms:
        sample = means(seeds, table, name, [db])[:, 0]
        common = means(seeds, table, name, [250, 255, 260, 265])
        print(name, "false and misses by class", sample[:, 20:24].sum(0), "common mean, p95, SCL calls",
              np.round([common[:, :, 11].mean(), np.quantile(common[:, :, 11], .95), *common.mean((0, 1))[12:15]], 3))
        print(name, db/100, "misses, severe, native, mean calls by width",
              np.round([250*sample[:, 0].sum(), sample[:, 4].sum(), 250*sample[:, 15].sum(), *sample.mean(0)[12:15]], 1))
        for candidate in ("guard", *FINAL):
            if name == candidate:
                continue
            delta = sample[:, 0]-means(seeds, table, candidate, [db])[:, 0, 0]
            print(candidate, "wins, ties, losses, pp saved, 95% limits", (delta > 0).sum(), (delta == 0).sum(),
                  (delta < 0).sum(), np.round(100*np.r_[delta.mean(), np.quantile(w@delta, [.025, .975])], 3))


def mechanism(table, seeds):
    data = local("mechanism", MECHANISM, 4801001, [250 if load_at(i) == 250 else None for i in range(60)])
    data.update(table)
    names = ("guard", *MECHANISM, "joint")
    samples = {name: means(seeds, data, name, [240])[:, 0] for name in names}
    n = len(seeds)
    w = np.random.default_rng(48001).multinomial(n, np.full(n, 1/n), size=10000)/n
    for name, a in samples.items():
        print(name, "mechanism miss/false/native %", np.round(100*a.mean(0)[[0, 1, 15]], 3))
        for ref in ("guard", "occupancy_model", "joint_sign"):
            if ref != name:
                y = samples[ref][:, 0]-a[:, 0]
                print("  vs", ref, np.round(100*np.r_[y.mean(), np.quantile(w@y, [.025, .975])], 3))


def primary():
    development()
    loads = dict(enumerate(map(load_at, range(120)), 4801001))
    sparse = dict(enumerate([0, 1, 2, 4, 10]*50, 4803001))
    arms = MAIN | FINAL
    table = local("primary") | local("finalist", FINAL)
    table.update(local("lower", LOWER, 4801007, [225]*12, step=10))
    wide = {name: (*LOWER[name], *grid) for name, grid in arms.items()}
    low = local("sparse", dict.fromkeys(arms, [250]), 4803001, list(sparse.values()))
    print("Audited", len(table), "high-load and", len(low), "sparse decisions")
    labels = {name: LABELS[name] for name in arms}
    history = OUT.parent/"dec45_power/analysis.json"
    write(OUT/"analysis", labels, table, loads, arms, low, sparse, {225: wide}, history)
    seeds = [s for s in loads if loads[s] == 250]
    for part in (seeds, seeds[:48], seeds[48:]):
        compare_panel(table, part, arms)
    common_point(table, seeds, arms)
    mechanism(table, seeds[:48])
    compare_panel(table, [s for s in loads if loads[s] == 225], wide)
    return loads, table, seeds, arms, labels


def main():
    loads, table, seeds, arms, labels = primary()
    mid = local("mid", MID, 4801001, [k if k == 250 else None for k in loads.values()])
    refined = {name: sorted(grid+MID[name]) for name, grid in arms.items()}
    print("Audited", len(mid), "additional energy decisions")
    write(OUT/"analysis/refined", labels, table | mid, dict.fromkeys(seeds, 250), refined)
    for part in (seeds, seeds[48:]):
        compare_panel(table | mid, part, refined)
    repeat = local("repeat", REPEAT, 4805001, NEARBY)
    high = dict(enumerate(NEARBY, 4805001))
    print("Audited", len(repeat), "fresh repeat decisions")
    write(OUT/"analysis/repeat", {n: LABELS[n] for n in REPEAT}, repeat, high, REPEAT)
    replicate = [s for s in high if high[s] == 250]
    compare_panel(repeat, replicate, REPEAT)
    stress = local("stress", STRESS, 4801001, [k if k == 250 else None for k in loads.values()])
    extra = local("extra", EXTRA, 4805001, NEARBY)
    print("Audited", len(stress), "additional +24 controls and", len(extra), "off-grid extensions")
    controls = arms | STRESS
    wider = {name: sorted(grid+EXTRA[name]) for name, grid in REPEAT.items()}
    write(OUT/"analysis/stress", {n: LABELS[n] for n in controls}, table | stress, dict.fromkeys(seeds, 250), controls)
    compare_panel(table | stress, seeds, controls)
    common_point(table | stress, seeds, controls)
    write(OUT/"analysis/extended", {n: LABELS[n] for n in wider}, repeat | extra, high, wider)
    compare_panel(repeat | extra, replicate, wider)


if __name__ == "__main__":
    main()
