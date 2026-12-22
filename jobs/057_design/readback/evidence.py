"""Summarize matched transfers and plot measured crossings after the 057 merge."""
import csv
from collections import defaultdict
from statistics import mean

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cluster57 as c
import report57 as report


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def transfers(folder, db):
    paired = {(r["panel"], r["test"], r["candidate"]): r for r in read(folder/"paired.csv") if r["control"] == "fixed"}
    rows = []
    for (p, arm, test), ref in db.items():
        if arm != "fixed":
            continue
        constrained = p.startswith(("m4k", "b128"))
        common = "shared" if p.startswith("m50") else "new"
        full = "finite" if constrained else common
        low = "limited" if constrained else common
        r = paired[p, test, low]
        rows.append(dict(panel=p, test=test, fixed=ref, rule=ref-db[p, "rule", test],
                         full=ref-db[p, full, test], cap200=ref-db[p, low, test], low=r["low"], high=r["high"]))
    report.write(folder/"transfer.csv", rows)
    transfer_plot(folder, rows)
    for test in ("sum10", "sum02"):
        subset = [r for r in rows if r["test"] == test]
        for a in ("rule", "full", "cap200"):
            print(test, a, sum(r[a] > 0 for r in subset), len(subset), "mean saving", round(mean(r[a] for r in subset), 3))
        print("Positive paired lower endpoints for cap200", sum(bool(r["low"]) and float(r["low"]) > 0 for r in subset))


def transfer_plot(folder, rows):
    labels = {"m4": "4 antennas", "m12": "12 antennas", "m16": "16 antennas", "m50": "50 antennas",
              "b64": "64 bits", "b128": "128 bits", "n4000": "4,000 uses", "n6400": "6,400 uses"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    fig.suptitle("Energy saved against the fixed 054 reference (dB)", fontsize=14, weight="bold")
    for ax, key, title in zip(axes, ("full", "cap200"), ("Capacity 320", "Capacity 200")):
        data = {(r["panel"], r["test"]): r[key] for r in rows}
        grid = np.array([[data[f"{p}k{k}", t] for t in ("sum10", "sum02") for k in (100, 200)] for p in labels])
        ax.imshow(grid, cmap="BrBG", vmin=-2.3, vmax=2.3, aspect="auto")
        for (i, j), x in np.ndenumerate(grid):
            ax.text(j, i, f"{x:+.2f}", ha="center", va="center", size=10, color="white" if abs(x)>1.20 else "#131e24")
        ax.set_title(title, loc="left", weight="bold", size=12, pad=10)
        ax.set_yticks(range(len(labels)), list(labels.values()))
        ax.set_xticks(range(4), ["10% · 100", "10% · 200", "2% · 100", "2% · 200"])
        ax.tick_params(length=0, pad=6)
        ax.axvline(1.5, color="white", lw=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.supxlabel("Columns show error target and active devices. Only the 4-antenna and 128-bit power tables change between panels.", size=9)
    fig.savefig(folder/"transfer.png", dpi=155)
    plt.close(fig)


def sensitivity(folder, db):
    """Omit each public bank and all its frames together. Use only paired measurements."""
    checks = {
        "m8k320": [("pilot", "new"), ("pilot", "strict"), ("strict", "new")],
        "m4k320": [("original", "split"), ("split", "finite")],
        "b128k320": [("new", "finite")],
        "steps8": [("no_fit", "new"), ("no_review", "new"), ("strict", "flat"), ("strict", "new")],
        "s300": [("scalar_base", "pair"), ("yan", "pair")],
        "s320": [("scalar_base", "pair"), ("yan", "pair")],
    }
    panels = [p for p, ids in c.schedule() if ids[0] == 0 and p.name in checks]
    archive = report.archive(panels)
    results = []
    for p in panels:
        grid = defaultdict(lambda: defaultdict(list))
        banks = np.array([p.seeds(i)[1] for i in range(p.frames)])
        for i in range(p.frames):
            for r in c.read(folder.parent, p, i, folder.parent.name) + archive.get((p.name, i), []):
                grid[r["arm"]][r["db"]].append(r["combined"])
        keep = np.vstack([np.ones(p.frames), banks != np.unique(banks)[:, None]])
        for test, target in [("sum10", .10), ("sum02", .02)]:
            crossings = {}
            for arm in {a for pair in checks[p.name] for a in pair}:
                levels, values = zip(*sorted(grid[arm].items()))
                means = (keep / keep.sum(1)[:, None]) @ np.array(values).T
                _, mids, _ = report.summary.crossing(levels, means[:, :, None], (target,))
                np.testing.assert_allclose(mids[0], db[p.name, arm, test])
                crossings[arm] = mids[1:]
            for a, b in checks[p.name]:
                d = crossings[a] - crossings[b]
                results.append(dict(panel=p.name, test=test, control=a, candidate=b, banks=len(d),
                                    finite=np.isfinite(d).sum(), low=d.min(), high=d.max()))
    report.write(folder/"sensitivity.csv", results)


def figure(folder, db):
    teal, blue, rust, grey = "#007463", "#435da1", "#be511a", "#565761"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    fig.suptitle("Required transmit energy  ·  100-bit messages", fontsize=15, weight="bold")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dfe5e9", lw=.75)
        ax.set_axisbelow(True)
    for ax, (prefix, test, title, ours) in zip(axes.flat, [
        ("g", "miss05", "Unit gain   /   5% missed", "joint"),
        ("m8k", "sum10", "8 antennas   /   10% combined", "new"),
        ("m8k", "sum02", "8 antennas   /   2% combined", "new"),
    ]):
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set(xlabel="Active devices", ylabel=r"Required $E_b/N_0$  (dB)", xlim=(0, 330))
        if prefix == "g":
            methods = [(ours, "Joint recovery", teal), ("dec38", "DEC-38 +24", blue), ("author", "Local Özates", rust)]
            markers = {k: spec[-1] for k, spec in c.g.PAPER.items()}
        else:
            methods = [(ours, "Wide, 18 bits", teal), ("strict", "Narrow, 19 bits", blue), ("pilot", "Local pilot", rust)]
            markers = c.t.job.compare.MARKERS if test == "sum10" else {}
        for (arm, label, color), fmt in zip(methods, ("o-", "s--", "^-")):
            pts = sorted((int(p[len(prefix):]), x) for (p, a, u), x in db.items()
                         if p.startswith(prefix) and a == arm and test == u and int(p[len(prefix):]) >= 10)
            ax.plot(*zip(*pts), fmt, color=color, lw=1.9, ms=4, label=label)
        if markers:
            ax.scatter(*zip(*markers.items()), color="#1b1c1e", marker="+", s=60, lw=1.5, label="Published ≈", zorder=5)
        ax.legend(frameon=False, fontsize=8.8, loc="upper left", ncol=2 if prefix != "g" else 1)
    ax = axes[1, 1]
    ax.set_title("8 antennas   /   320 devices, fresh frames", loc="left", weight="bold", fontsize=11)
    nodes = read(folder/"nodes.csv")
    for arm, label, color, fmt in (("new", "Wide", teal, "o-"), ("strict", "Narrow", blue, "s--"), ("flat", "Equal", grey, "^-")):
        pts = sorted((float(r["db"]), 100*float(r["combined"])) for r in nodes if r["panel"]=="steps8" and r["arm"]==arm)
        ax.semilogy(*zip(*pts), fmt, color=color, lw=1.9, ms=4, label=label)
    ax.set(xlabel=r"Transmit $E_b/N_0$  (dB)", ylabel="Combined error (%)", ylim=(.5, 100))
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], labels=["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    for y in [2, 10]:
        ax.axhline(y, ls=":", lw=1, c=rust)
    ax.legend(frameon=False, fontsize=9)
    fig.supxlabel("Unit gain uses 30,000 real symbols. Independent Rayleigh fading uses 3,200 complex symbols. Lower is better.", fontsize=9)
    fig.savefig(folder/"comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    folder = c.g.OUT/c.release()/"analysis"
    db = {(r["panel"], r["arm"], r["test"]): float(r["db"]) if r["db"] else np.nan for r in read(folder/"thresholds.csv")}
    transfers(folder, db)
    sensitivity(folder, db)
    figure(folder, db)
