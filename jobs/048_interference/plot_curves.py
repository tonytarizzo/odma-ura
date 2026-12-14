"""Paired system curves, scores and threshold uncertainty. All input actions have been audited."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from curve_stats import COLUMNS, best, compare, endpoint, interval, means, resample

COLORS = ("#596775", "#8266b2", "#b35228", "#b58918", "#006e84", "#a22764", "#538630", "#17396b",
          "#1288c5", "#876040", "#08a289", "#837c18", "#dd433e", "#5b3d99")
MARKS = ("o", "s", "D", "^", "o", "v", "P", "X", "v", "h", "D", "s", "o", "^")


def number(v):
    return f"{v:.3f}" if np.isfinite(v) else "open"


def band(bounds):
    return " to ".join(map(number, bounds))


def plot(path, labels, table, seeds, arms, k):
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.7), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.10, right=.965, top=.715 if len(arms)>12 else .76 if len(arms)>8 else .79, bottom=.13, hspace=.15)
    fig.text(.10, .94, f"Energy and recovery at {k} active users", size=17, weight="bold", color="#162e47")
    fig.text(.10, .898, f"100 useful bits   /   30,000 uses   /   {len(seeds)} paired frames per point   /   95% pointwise intervals",
             size=10, color="#43576d")
    n = len(seeds)
    weights = np.random.default_rng(48001).multinomial(n, np.full(n, 1/n), size=10000)/n
    lowest = np.inf
    for i, (name, db) in enumerate(arms.items()):
        data = means(seeds, table, name, db)
        x = np.asarray(db)/100.
        for j, ax in enumerate(axes):
            y = 100*data[:, :, j]
            lo, hi = np.quantile(weights @ y, [.025, .975], axis=0)
            if j == 0:
                lowest = min(lowest, lo.min())
            color = COLORS[i%len(COLORS)]
            ax.fill_between(x, lo, hi, color=color, alpha=.085, lw=0)
            ax.plot(x, y.mean(0), color=color, marker=MARKS[i%len(MARKS)], ms=3.6, lw=1.7, label=labels[name],
                    ls="--" if name in ("known", "oz") else "-")
    for ax, level, ylabel in zip(axes, (5, 2), ("Missed reports (%)", "False reports among outputs (%)")):
        ax.axhline(level, color="#2d3742", lw=.95, ls=(0, (3, 3)), zorder=0)
        ax.set_ylabel(ylabel, size=10, labelpad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(True, lw=.45, color="#c5cdd5", alpha=.6)
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
    axes[0].set_yscale("symlog", linthresh=.5, linscale=.5)
    axes[0].set_ylim(.95 if lowest > 1 else 0, min(100, max(12, 1.1*axes[0].get_ylim()[1])))
    axes[0].yaxis.set_major_locator(FixedLocator([0, .2, .5, 1, 2, 5, 10, 20, 50, 100]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axes[1].set_xlabel("Mean $E_b/N_0$ (dB)", size=11)
    axes[1].set_ylim(0, max(2.2, axes[1].get_ylim()[1]))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.09, .888),
               ncol=4 if len(arms)>6 else 3, frameon=False, fontsize=8.1, columnspacing=1.1)
    fig.text(.10, .035, "Dashed horizontal lines mark the 5% and 2% limits. The true-count receiver is an oracle. "
             "Miss scale is linear below 0.5%.", color="#43576d", size=8.3)
    fig.savefig(path)
    plt.close(fig)


def gains(path, labels, table, seeds, arms, k):
    results = resample(seeds, table, arms)
    refs = {"Blind DEC-38": best(results), "True K · DEC-38": results["known"]}
    rows = [(arm, name, compare(draws, results[arm])) for arm in arms if arm not in ("known", "dec6", "dec12", "dec24")
            for name, draws in refs.items() if arm != "oz"]
    ends = [v for _, _, d in rows for v in d["grid"] if np.isfinite(v)]
    lo, hi = min([0., *ends])-.04, max([.30, *ends])+.04
    fig, ax = plt.subplots(figsize=(9, 2.1+.43*len(rows)))
    fig.subplots_adjust(left=.40, right=.92, top=.73, bottom=.24)
    fig.text(.04, .90, f"Energy saved at {k} users", size=16, weight="bold", color="#162e47")
    fig.text(.04, .81, "Positive favors the candidate. Dark bars give paired 95% intervals. Pale bars include grid resolution.",
             size=10, color="#43576d")
    fig.text(.04, .738, "Candidate", size=9, weight="bold")
    fig.text(.24, .738, "Compared with", size=9, weight="bold")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-.8, len(rows)+.25)
    ax.axvline(0, color="#5f6e78", lw=.9)
    ax.axvline(.30, color="#845118", ls=(0, (3, 3)), lw=1.)
    ax.set_xlabel("Reduction in required mean $E_b/N_0$ (dB)", size=10)
    ax.set_yticks([])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.grid(axis="x", lw=.5, color="#dde3e9")
    ax.tick_params(labelsize=9)
    for i, (arm, title, d) in enumerate(rows):
        y = len(rows)-i-1
        col = COLORS[list(arms).index(arm)%len(COLORS)]
        if i % 2 == 0:
            label = labels[arm].replace(" · ", "\n", 1)
            ax.text(-.69, y-.5, label, va="center", color=col, weight="bold", fontsize=8.5, transform=ax.get_yaxis_transform())
        ax.text(-.305, y, title, va="center", fontsize=8.5, transform=ax.get_yaxis_transform())
        for key, width, alpha in (("grid", 7, .23), ("linear", 2.4, 1)):
            a, b = d[key]
            ax.plot([max(a, lo), min(b, hi)], [y, y], lw=width, alpha=alpha, c=col, solid_capstyle="butt")
            for v, edge, marker in [(a, lo, "<"), (b, hi, ">")]:
                if not np.isfinite(v):
                    ax.plot(edge, y, marker, ms=5, c=col, clip_on=False)
        ax.plot(d["point"], y, "o", ms=7, c=col, mec="white")
        ax.text(1.02, y, number(d["point"]), ha="left", va="center", fontsize=9, transform=ax.get_yaxis_transform())
    fig.text(.04, .035, "Dashed line marks 0.30 dB. Arrows denote open limits. The blind control uses the best fixed DEC-38 margin.",
             color="#43576d", size=8.6)
    fig.savefig(path)
    plt.close(fig)


def cost_nodes(labels, table, seeds, arms, draws):
    """Compare actual nodes after a persistent error pass. Do not interpolate timing or infer a latency guarantee."""
    costs, first, false = {}, {}, {}
    for name, grid in arms.items():
        if name in ("known", "oz"):
            continue
        samples = means(seeds, table, name, grid)
        t = samples[:, :, COLUMNS.index("seconds")]
        costs[name] = np.column_stack((t.mean(0), np.quantile(t, .95, axis=0)))
        _, point, hi = draws[name][0]
        if np.isfinite(point):
            first[name] = list(grid).index(round(hi*100))
            false[name] = np.interp(point, np.asarray(grid)/100, samples[:, :, 1].mean(0))

    refs = [r for r in ("dec24", "joint") if r in arms]
    heads = [f"Within 2× {labels[r]} (dB)" for r in refs]
    lines = ["", "### Cost at the first persistent pass", "",
             "False risk is interpolated at the crossing. Times use the first measured persistent pass. The final columns "
             "show the earliest passing node from there that also meets both time limits against the reference at its "
             "own first pass. These are observed times. Open means an unbracketed crossing or no qualifying node.", "",
             "| System | Pass dB | False | Mean s | p95 s | " + " | ".join(heads) + " |", "|---|"+"---:|"*(4+len(refs))]
    for name, times in costs.items():
        values = ["open"]*(4+len(refs))
        if name in first:
            i = first[name]
            grid = np.asarray(arms[name])/100
            values[:4] = [f"{grid[i]:.2f}", f"{false[name]:.3%}", *(f"{v:.2f}" for v in times[i])]
            for j, ref in enumerate(refs):
                if ref in first:
                    ok = (times[i:] <= 2*costs[ref][first[ref]]).all(axis=1)
                    if ok.any():
                        values[4+j] = f"{grid[i+ok.argmax()]:.2f}"
        lines.append(f"| {labels[name]} | " + " | ".join(values) + " |")
    return lines


def thresholds(labels, table, seeds, arms, membership):
    draws = resample(seeds, table, arms, membership)
    rows = ["| System | Estimate (dB) | Measured bracket | Paired bootstrap 95% | Including grid |",
            "|---|---:|---:|---:|---:|"]
    for name, d in draws.items():
        rows.append(f"| {labels[name]} | {number(d[0, 1])} | {band(d[0, [0, 2]])} | "
                    f"{band(interval(endpoint(d[1:], 0), endpoint(d[1:], 2)))} | {band(interval(d[1:, 0], d[1:, 2]))} |")
    rows.extend(["", "Positive differences favor the candidate. The blind reference takes the lowest of the tested "
                 "DEC-38 margin thresholds in each resample.", "",
                 "| Reference less candidate | dB | Bootstrap 95% | Including grid | Open draws |", "|---|---:|---:|---:|---:|"])
    for name in draws:
        if name in ("known", "dec6", "dec12", "dec24", "oz"):
            continue
        refs = {"Best blind": best(draws), "True K": draws["known"]}
        if "dec24" in draws:
            refs["Best of +6/+12"] = best(draws, ("dec6", "dec12"))
        if name != "guard":
            refs["Job 047"] = draws["guard"]
        if "oz" in draws:
            refs["Local Özates reconstruction"] = draws["oz"]
        if name in ("rescue", "adapted", "redesign", "wide", "cascade", "power14") and "joint" in draws:
            refs["Job 048"] = draws["joint"]
        if name in ("redesign", "wide", "cascade") and "adapted" in draws:
            refs["Adapted DEC-38"] = draws["adapted"]
        if name == "redesign" and "power14" in draws:
            refs[labels["power14"]] = draws["power14"]
        if name == "wide" and "redesign" in draws:
            refs[labels["redesign"]] = draws["redesign"]
        if name == "cascade":
            for key in ("redesign", "rescue", "wide", "power14"):
                if key in draws:
                    refs[labels[key]] = draws[key]
            controls = tuple(k for k in draws if k not in ("known", "oz", "cascade"))
            refs["Best fixed blind alternative"] = best(draws, controls)
        for title, base in refs.items():
            c = compare(base, draws[name])
            rows.append(f"| {title} less {labels[name]} | {number(c['point'])} | {band(c['linear'])} | "
                        f"{band(c['grid'])} | {c['censored']} |")
    if not membership and "cascade" in arms and "joint" in arms:
        rows.extend(cost_nodes(labels, table, seeds, arms, draws))
    return rows


def paper_comparison(directory, labels, table, seeds, arms, history):
    """Figure 3 reports only a threshold for this setup. The complete local receiver has its own curve."""
    import json
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=.085, right=.96, top=.58 if len(arms)>13 else .63 if len(arms)>8 else .70, bottom=.22)
    fig.text(.085, .91, "Polar ODMA at 250 users", size=17, weight="bold", color="#162e47")
    fig.text(.085, .835, "100 useful bits   /   30,000 uses   /   5% membership error   /   published point read from Figure 3",
             color="#43576d", size=10)
    for i, (arm, grid) in enumerate(arms.items()):
        if arm in ("dec6", "regions"):
            continue
        error = 100*means(seeds, table, arm, grid)[:, :, 2].mean(0)
        ax.plot(np.asarray(grid)/100., error, lw=1.6, color=COLORS[i%len(COLORS)], ms=4, marker=MARKS[i%len(MARKS)],
                label=labels[arm], ls="--" if arm in ("known", "oz") else "-")
    if history:
        old = json.loads(history.read_text())
        x = [d for d in old["grid_cdb"] if 220 <= d <= 370]
        y = [100*old["energies"][str(d)]["three"]["shortlist_native"]["totals"]["list_misses"]/old["copies_per_energy"] for d in x]
        ax.plot(np.array(x)/100., y, color="#8b507d", ls="--", marker="s", ms=4, label="045 · Prior reconstruction")
    ax.axhline(5, lw=.9, ls=":", color="#51677b")
    ax.plot(2.70, 5., "o", ms=11, mec="#e00087", mfc="none", mew=2.1, label="Published polar ≈2.70 dB", zorder=10)
    ax.annotate("Figure 3", (2.70, 5.), xytext=(20, 21), textcoords="offset points", color="#ad0068", fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#ad0068", shrinkB=6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color="#bbc9d4", lw=.5, alpha=.6)
    ax.set_axisbelow(True)
    ax.set_yscale("symlog", linthresh=1, linscale=.4)
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_ylabel("Membership PUPE (%)")
    ax.set_xlabel("Mean $E_b/N_0$ (dB)")
    ax.tick_params(labelsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(-.015, 1.01), fontsize=8.1, ncol=4 if len(arms)>6 else 3,
              frameon=False, columnspacing=1.25)
    source = "The prior reconstruction uses 256 different frames." if history else "The local reconstruction uses the same paired frames."
    fig.text(.085, .04, source+"  The published marker has no paired error bars. Log scale above 1%.", color="#43576d", size=8.3)
    fig.savefig(directory/"paper-k250.pdf")
    plt.close(fig)
    r = resample(seeds, table, arms, membership=True)
    cap = resample(seeds, table, arms, membership="capped")
    url = "https://repository.bilkent.edu.tr/server/api/core/bitstreams/8f945603-60c8-4ac2-bbf3-ce194fce9025/content#page=4"
    rows = ["### Membership comparison with the paper", "", "[Membership plot](paper-k250.pdf)", "",
            f"The proposed polar marker in [Özates, Kazemi and Duman, Figure 3]({url}) is about 2.70 dB. "
            "Gaps against that figure are approximate and unpaired. The capped column uses a worst-case upper bound "
            "on membership losses after arbitrary truncation to K. The reconstruction is local.", "",
            "| System | Membership dB | Figure less local (dB) | Capped bound (dB) |", "|---|---:|---:|---:|"]
    for arm in arms:
        e = r[arm][0, 1]
        gap = f"≈{2.70-e:z.2f}" if np.isfinite(e) else "open"
        rows.append(f"| {labels[arm]} | {number(e)} | {gap} | {number(cap[arm][0, 1])} |")
    for db in (250, 270):
        if not all(db in grid for grid in arms.values()):
            continue
        rows.extend(["", f"At {db/100:.2f} dB on the same {len(seeds)} frames", "",
                     "| Receiver | Membership PUPE | Missed copies | False among outputs |", "|---|---:|---:|---:|"])
        for arm in arms:
            miss, false, pupe = means(seeds, table, arm, [db])[:, 0, :3].mean(0)
            rows.append(f"| {labels[arm]} | {pupe:.3%} | {miss:.3%} | {false:.3%} |")
    return rows+[""]


def write(directory, labels, table, loads, grid, low=None, sparse_loads=None, extensions=None, history=None, reported=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    default = grid if isinstance(grid, dict) else dict.fromkeys(labels, grid)
    plans = dict.fromkeys(loads.values(), default)
    if extensions:
        plans.update(extensions)
    lines = ["# Matched energy curves", "", "Errors are per-frame fractions. The first persistent pass needs ≤5% misses, "
             "≤2% false among outputs and ≤1% idle alarms. The sparse router bounds idle alarms by 0.02%. "
             "Linear estimates use adjacent energies. Intervals resample paired frames 10,000 times. "
             "Open means the grid cannot bound that end. See scores.csv for all loads and costs.", ""]
    with (directory/"scores.csv").open("w", newline="") as f:
        out = csv.writer(f)
        columns = ["reported_bias", "reported_mae", "reported_exact"] if reported is not None else []
        out.writerow(["load", "arm", "db", "frames", *COLUMNS, "p95_seconds", *columns])
        groups = [(table, loads, plans)]
        if low is not None:
            groups.append((low, sparse_loads, dict.fromkeys(sparse_loads.values(), dict.fromkeys(labels, [250]))))
        for data, index, group in groups:
            for k in sorted(group):
                seeds = [s for s, load in index.items() if load == k]
                for name, dbs in group[k].items():
                    for db, sample in zip(dbs, means(seeds, data, name, dbs).transpose(1, 0, 2)):
                        extra = [""]*len(columns)
                        if columns and name in ("wide", "cascade"):
                            error = np.array([reported[s, name, db]-k for s in seeds])
                            extra = [error.mean(), np.abs(error).mean(), (error == 0).mean()]
                        out.writerow([k, name, db/100, len(seeds), *sample.mean(0), np.quantile(sample[:, 11], .95), *extra])
    for k in (250, 225):
        seeds = [s for s, load in loads.items() if load == k]
        if not seeds:
            continue
        arms = plans[k]
        plot(directory/f"energy-k{k}.pdf", labels, table, seeds, arms, k)
        gains(directory/f"gains-k{k}.pdf", labels, table, seeds, arms, k)
        lines.extend([f"## {k} users across {len(seeds)} paired frames", "", f"[Energy curves](energy-k{k}.pdf)",
                      f"[Paired savings](gains-k{k}.pdf)", ""])
        if k == 250 and (history or "oz" in arms):
            lines.extend(paper_comparison(directory, labels, table, seeds, arms, history))
        for membership in (False, True):
            lines.extend(["### Membership only" if membership else "### Joint constraint", "",
                          *thresholds(labels, table, seeds, arms, membership), ""])
    (directory/"summary.md").write_text("\n".join(lines)+"\n")
