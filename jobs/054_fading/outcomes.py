"""Paired frame outcomes and the effect of the terminal review in the completed Job 054 array."""
import json

import matplotlib
import numpy as np

import final54 as job


def error(r, review=True):
    # The placement review only appends reports after all cancellation passes.
    removed = 0 if review else len(r["extra"])
    correct = 0 if review else r["review_ok"]
    return (r["membership"] + correct) / r["k"] + (r["false"] - removed + correct) / max(1, r["length"] - removed)


def paired(rows, arm, m, k, db=None):
    def select(a):
        return {(r["seed"], r["db"]): r for r in rows if r["arm"] == a and r["m"] == m and r["k"] == k
                and (db is None or r["db"] == db)}

    control, final = select(arm), select("final")
    return [(r, final[key]) for key, r in control.items()]


def diagnostics(rows):
    for m, k in [(8, 250), (8, 320), (16, 320)]:
        pairs = paired(rows, "adaptive", m, k)
        diff = np.array([error(x) - error(y) for x, y in pairs])
        runtime = sum(y["seconds"] for x, y in pairs) / sum(x["seconds"] for x, y in pairs)
        print(m, k, "retry better/tied/worse", *(int(p.sum()) for p in (diff > 0, diff == 0, diff < 0)),
              "false before/after", *(sum(r["false"] for r in arm) for arm in zip(*pairs)), "time ratio", round(runtime, 2))
    for arm in ("base", "adaptive", "final"):
        curve = [r for r in rows if r["m"] == 8 and r["k"] == 320 and r["arm"] == arm]
        grid = sorted({r["db"] for r in curve})
        for review in ([True] if arm == "base" else [False, True]):
            means = np.array([np.mean([error(r, review) for r in curve if r["db"] == db]) for db in grid])
            _, mid, _ = job.summary.crossing(grid, means[None, :, None], (.1,))
            print(arm, "all reports" if review else "before review", round(mid[0], 4), "dB")


def plot(rows, dest):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, green = "#183549", "#008271"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    fig.subplots_adjust(left=.08, right=.975, bottom=.17, top=.70, wspace=.10)
    fig.text(.03, .91, "When cancellation stalls, a few frames can set the average", size=16, weight="bold", color=ink)
    fig.text(.03, .842, "8 independent Rayleigh antennas   /   Each line joins two designs on the same draw   /   Lower is better",
             color="#546778")
    controls = [("paper", 300, -3., "Pilot reconstruction", "#804b84"), ("equal", 320, -4.4, "Equal energy", "#bd602b")]
    for ax, (arm, k, db, label, color) in zip(axes, controls):
        pairs = paired(rows, arm, 8, k, db)
        a, b = 100 * np.array([(error(x), error(y)) for x, y in sorted(pairs, key=lambda pair: error(pair[0]))]).T
        rank = np.arange(1, len(a) + 1)
        ax.set_yscale("asinh", linear_width=3)
        ticks = [0, 2, 5, 10, 20, 40, 80, 110]
        ax.set_yticks(ticks, ticks)
        ax.set_ylim(-.35, 125)
        ax.set_xticks([1, *range(5, len(a) - 2, 5), len(a)])
        ax.minorticks_off()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=ink)
        ax.grid(axis="y", color="#e5ebef")
        ax.axhline(10, color="#86979f", ls="--", lw=1)
        ax.vlines(rank, a, b, color="#9daeb9", lw=1.35)
        ax.scatter(rank, a, color=color, s=20, marker="s", zorder=3)
        ax.scatter(rank, b, color=green, s=20, zorder=3)
        ax.set_title(f"{k} devices   /   {db:+.1f} dB", loc="left", color=ink, weight="bold", pad=25)
        ax.text(0, 1.025, f"■  {label}   {a.mean():.2f}%", color=color, transform=ax.transAxes, size=10)
        ax.text(.65, 1.025, f"●  Four levels   {b.mean():.2f}%", color=green, transform=ax.transAxes, size=10)
        ax.set_xlabel(f"Frames ranked by {label.lower()} error", color=ink)
    axes[0].set_ylabel("Combined error (%)", color=ink)
    fig.text(.03, .02, "Miss and false fractions sum to a score that can exceed 100%. The 10% target applies to the mean. Small errors are enlarged.",
             color="#546778", size=9)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    code, tasks = job.release(), job.schedule()
    root = job.f.OUT / "cluster" / code
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["release"] != code or manifest["tasks"] != json.loads(json.dumps(tasks)):
        raise ValueError("Different Job 054 manifest")
    data = [r for task in tasks for r in job.read(root, task, code)]
    diagnostics(data)
    plot(data, job.f.OUT / "outcomes.png")
