"""Audit a CX3 snapshot without changing either the Job 048 release or its complete merge."""
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby

import numpy as np
from scipy.stats import chi2

from trials import paired
import curves
from curve_stats import COLUMNS, best, compare, crossing, interval, means, resample
from plot_curves import plt, write

OUT = curves.CLUSTER/"partial"
ARMS = (curves.JOB/"curves.sh").read_text().split("arms=(")[1].split(")")[0].split()
GRID = {a: curves.PAPER_GRID if a == "oz" else curves.LOWER_GRID if a in curves.DESIGNS or a == "joint" else curves.GRID
        for a in ARMS}
LOW = dict.fromkeys(ARMS, [250])
STEPS = ["dec24", "joint", "power14", "redesign", "wide", "cascade"]
LABELS = ["Blind DEC-38 +24", "048, original signal", "Change powers", "Add one prefix bit", "Widen search", "Review decisions"]


def spans(ids):
    groups = [[i for _, i in g] for _, g in groupby(enumerate(sorted(ids)), key=lambda p: p[1]-p[0])]
    return ", ".join(str(g[0]) if len(g) == 1 else f"{g[0]}–{g[-1]}" for g in groups) or "none"


def coverage(codes):
    ids, files = [], 0
    low = list(curves.LOW)
    for i, s in enumerate(curves.HIGH, 1):
        trials = [(s, GRID)]
        if i <= len(low):
            trials.append((low[i-1], LOW))
        paths = [curves.filename(curves.CLUSTER, a, seed, codes[a], g[a]) for seed, g in trials for a in ARMS]
        if all(p.is_file() for p in paths):
            ids.append(i)
            files += len(paths)
    return ids, files


def count_check(k, db, seeds, table, reported):
    x = means(seeds, table, "cascade", [db])[:, 0, :]
    wide = means(seeds, table, "wide", [db])[:, 0, :]
    length, missed, false = (x[:, COLUMNS.index(col)] for col in ("length","miss_count","false_count"))
    if not np.array_equal(k-length, missed-false):
        raise ValueError("Inconsistent multiset scores")
    final = np.array([reported[s, "cascade", db] for s in seeds])
    # A fully correct aggregate leaves just thermal noise. The +0.5 accounts for rounding in residual.revise.
    n, weak = paired.radio.N, .69
    v = 1/(200*10**(db/1000))
    gap = int(np.ceil(.5+v*(chi2.isf(.01, n)-n)/weak))
    bound = chi2.sf(n+(gap-.5)*weak/v, n)
    flag = final-length >= gap
    return [f"### {k} users at {db/100:.2f} dB", "",
            f"Full review versus wide search alone saved {(wide[:,19]-missed).sum():.0f} misses and "
            f"{(wide[:,20]-false).sum():.0f} false copies. The mean time difference was {(x[:,11]-wide[:,11]).mean():+.3f} s.", "",
            f"Mean absolute error, initial count {x[:,6].mean():.3f}, returned length {abs(length-k).mean():.3f}, "
            f"residual count {abs(final-k).mean():.3f}. Exact residual counts {sum(final == k)}/{len(x)}. "
            f"Mean length {length.mean():.2f}. Missed {missed.sum():.0f}, false {false.sum():.0f}. "
            f"Severe frames {int(x[:,4].sum())} contributed {missed[x[:,4]>0].sum():.0f} misses.", "",
            f"A residual count at least {gap} above length flagged {sum(flag)}/{len(x)} frames. "
            f"{sum((length<k)&flag)} had too few outputs, {sum((missed>0)&flag)} had misses. "
            f"They contained {missed[flag].sum():.0f} missed copies. The joint probability bound is {bound:.4%}. "
            f"Even at zero gap {sum((length==final)&(missed>0))}/{sum(length==final)} frames had misses. "
            f"Filling to the reported count while keeping the current list would introduce at least "
            f"{np.maximum(final-length-missed,0).sum():.0f} new false copies.", ""]


def detail(k, seeds, table, reported):
    draws = resample(seeds, table, GRID)
    lines = [f"## {k} active, {len(seeds)} paired frames", "",
             "The first line compares to the best of the three blind DEC-38 margins in every resample. "
             "The following lines give successive changes along one design path. Positive means less energy.", "",
             "| Comparison | Saved dB | Paired 95% including grid |", "|---|---:|---:|"]
    pairs = [("Best blind DEC-38 to full 049", best(draws), draws["cascade"])]
    pairs.extend((f"{a} to {b}", draws[a], draws[b]) for a, b in zip(STEPS, STEPS[1:]))
    for name, a, b in pairs:
        delta = compare(a, b)
        lo, hi = delta["grid"]
        lines.append(f"| {name} | {delta['point']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines += ["", "### Sensitivity of required energy in dB", "",
              "| Miss / false limits | DEC-38 +24 | 048 | 049 wide | 049 full |", "|---|---:|---:|---:|---:|"]
    for m, f in [(4,2), (5,1), (5,2), (5,3), (6,2)]:
        points = []
        for a in ("dec24", "joint", "wide", "cascade"):
            risk = means(seeds, table, a, GRID[a])[:, :, :2].mean(0, keepdims=True)
            points.append(crossing(GRID[a], risk, np.array([m,f])/100)[0,1])
        lines.append(f"| {m}% / {f}% | " + " | ".join(f"{p:.3f}" for p in points) + " |")
    lines.extend(["", "### Sensitivity to the returned frames", "",
                  "The split is in scheduled order. All energies of each frame stay together.", "",
                  "| Subset | Frames | DEC-38 +24 | 049 full | Saving (dB) |", "|---|---:|---:|---:|---:|"])
    for part, group in zip(("First", "Second"), np.array_split(seeds, 2)):
        if not len(group):
            continue
        values = []
        for a in ("dec24", "cascade"):
            risk = means(group, table, a, GRID[a])[:, :, :2].mean(0, keepdims=True)
            values.append(crossing(GRID[a], risk)[0,1])
        a, b = values
        gap = f"{a-b:.3f}" if np.isfinite([a, b]).all() else "open"
        lines.append(f"| {part} | {len(group)} | {a:.3f} | {b:.3f} | {gap} |")
    lines.append("")
    for db in ([210,215,220,250] if k == 250 else [185,190,200]):
        lines.extend(count_check(k, db, seeds, table, reported))
    return lines, draws


def figure(seeds, table, draws):
    colors = ["#4c596e", "#4779b3", "#0e8379", "#ce8233", "#8b62a8", "#9f3650"]
    fig, (ax, gain) = plt.subplots(1, 2, figsize=(12.8, 5.55), gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.065, right=.932, bottom=.20, top=.755, wspace=.56)
    fig.text(.055,.90,"Which changes reduce the energy needed at 250 users?", weight="bold", size=17, color="#172d44")
    fig.text(.055,.835,f"Job 048 snapshot    /    {len(seeds)} paired frames per point    /    100 information bits    /    30,000 real samples",
             size=10, color="#475970")
    for i, (a, label, color) in enumerate(zip(STEPS, LABELS, colors)):
        x = np.array(GRID[a])/100.
        val = means(seeds, table, a, GRID[a]).mean(0)[:,0]*100
        ax.plot(x, val, lw=2, c=color, ls="--" if a=="wide" else "-")
        dist = draws[a]
        lo,hi = interval(dist[1:,0],dist[1:,2])
        gain.plot([lo,hi],[i,i],lw=5,c=color,solid_capstyle="round",alpha=.38)
        gain.scatter(dist[0,1],i,c=color,s=42,zorder=4)
        gain.text(1.035,i,f"{dist[0,1]:.3f}",ha="left",va="center",color=color,weight="bold",transform=gain.get_yaxis_transform())
    gain.set_yticks(range(len(STEPS)),LABELS)
    for label,color in zip(gain.get_yticklabels(),colors):
        label.set_color(color)
    gain.set_ylim(len(STEPS)-.5,-.5)
    gain.set_title("Required energy at 5% missed and ≤2% false",size=11,pad=12)
    ax.set_title("Mean missed copies (%)",size=11,pad=12)
    ax.set(xlim=(1.99,2.81),ylim=(0,16))
    ax.axhline(5,ls=":",color="#354556")
    ax.set_yticks([0,2,5,8,12,16])
    for axis in (ax,gain):
        axis.set_xlabel(r"Mean $E_b/N_0$ (dB)",labelpad=7)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.tick_params(length=0,pad=6, labelsize=9)
        axis.grid(axis="x",alpha=.28)
    fig.text(.055,.045,"Curves above 16% are clipped. Bars show 95% frame-bootstrap intervals including grid spacing. The final two curves nearly coincide.",
             color="#475970",size=9)
    fig.savefig(OUT/"comparison.png",dpi=155)
    plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", action="store_true", help="Use only original indices 1–109 and 123–236")
    args = p.parse_args()
    release, codes = curves.release(ARMS)
    ids, files = coverage(codes)
    if args.snapshot:
        ids = [*range(1,110), *range(123,237)]
        files = len(ids)*2*len(ARMS)
    high = {s:k for i,(s,k) in enumerate(curves.HIGH.items(),1) if i in ids}
    low = {s:k for i,(s,k) in enumerate(curves.LOW.items(),1) if i in ids}
    if not {225,250} <= set(high.values()):
        p.error("No complete paired comparison at both 225 and 250")
    reported = {}
    table = curves.merge(curves.CLUSTER, ARMS, codes, high, GRID, reported)
    sparse = curves.merge(curves.CLUSTER, ARMS, codes, low, LOW, reported)
    print(len(table)+len(sparse), "verified decisions", flush=True)
    write(OUT, {a:curves.LABELS[a] for a in ARMS}, table, high, GRID, sparse, low, reported=reported)
    summary = OUT/"summary.md"
    note = ["# Job 048 paired returns", "", f"**Snapshot, {len(ids)}/{len(curves.HIGH)} scheduled indices.** "
            f"Records from indices {spans(ids)}. Missing {spans(set(range(1,len(curves.HIGH)+1))-set(ids))}. "
            f"Verified {files:,} files and {len(table)+len(sparse):,} decisions. "
            f"Release `{release}`. Intervals describe available complete frames only. Missing jobs may differ.", "",
            "![Energy comparison](comparison.png)", "",
            "| Users | Frames | 049 missed copies | 049 false copies |", "|---:|---:|---:|---:|"]
    for k, n in sorted(Counter([*high.values(),*low.values()]).items()):
        data, plan = (sparse, low) if k < 225 else (table, high)
        samples = means([s for s, v in plan.items() if v == k], data, "cascade", [250])[:, 0, :]
        note.append(f"| {k} | {n} | {samples[:,19].sum():.0f} | {samples[:,20].sum():.0f} |")
    note.extend(["", "Counts in the table are at a common 2.50 dB. A frame uses one public bank, one message draw and one noise draw. "
            "Timing includes setup and retries. Aggregating receiver times double-counts shared work.", "",
            "## Receiver changes and count diagnostics", "",
            "The count check flags frames for further search. For a correct output the residual is the original noise. "
            "With weak packet energy 0.69, rounding to a gap of g or more needs excess energy at least (g−0.5) × 0.69. "
            "Choose the smallest integer g with a known-noise chi-square upper tail of at most 1%. "
            "This bounds the probability of flagging AND having an entirely correct output. "
            "It gives no conditional probability or recovery guarantee.", ""])
    for k in [250,225]:
        seeds = [s for s, n in high.items() if n == k]
        lines, draws = detail(k, seeds, table, reported)
        note.extend(lines)
        if k == 250:
            figure(seeds, table, draws)
    summary.write_text("\n".join(note)+summary.read_text())
    print(summary)


if __name__ == "__main__":
    main()
