"""Report figures. Build after the audited paired curve runs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
import numpy as np

from gaps import density, project
from evidence51 import OUT, MAIN, BUDGET, FIXED, campaign, rows
from receiver import power

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "text.color": "#18212b", "axes.edgecolor": "#72808a", "axes.titlelocation": "left"})
NAVY, WARM, GRAY, TEAL = "#374c88", "#b55024", "#6a7880", "#006c69"


def folds():
    a, _, b = np.sqrt(np.unique(power.powers("unaware"))/256)
    v = 1/(200*10**.35)
    z = np.linspace(-2.5, 2.5, 1201)
    y = a*z
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), layout="constrained")
    for ax, sign, title in zip(axes, (0., .55), ("Fair rival signs", "Biased rival signs")):
        q = .98
        raw = density(y, a, b, v, q, sign)
        fitted, _, _ = project(raw, y, a, b, v, q, sign)
        center = -v*np.arctanh(sign)/b/a
        ax.axhline(0., color=GRAY, lw=.65)
        ax.axvline(center, color=GRAY, lw=.65)
        ax.fill_between(z, raw, fitted, color="#edd2bc", alpha=.75)
        ax.plot(z, raw, color=TEAL, lw=1.9, label="Exact")
        ax.plot(z, fitted, color=WARM, dashes=(3, 2), lw=1.5, label="Best monotone")
        ax.set(title=title, xlabel="Residual / desired amplitude", ylim=(-3.5, 3.5), xlim=(-2.5, 2.5))
    axes[0].set_ylabel("Log likelihood ratio")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(OUT/"folds.pdf")
    plt.close(fig)


def curves():
    data = list(rows("curve", []))
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.1), layout="constrained", sharex=True)
    for arm, label, color, mark in [(campaign.DEC, "DEC-38 +24", GRAY, "s"), (campaign.OLD, "048", "#8c6f3a", "x"),
                                    (campaign.NEW, "049", NAVY, "v"), (FIXED, "050", WARM, "^"),
                                    (BUDGET, "051 one rival", "#995991", "d"), (MAIN, "051 all rivals", TEAL, "o")]:
        sample = [r for r in data if r["arm"] == arm and r["k"] == 250]
        grid = sorted({r["db"] for r in sample})
        for ax, metric in zip(axes, ("miss", "false")):
            def rate(r):
                f = r["final"]
                return 100*f[metric]/(250 if metric == "miss" else max(f["length"], 1))
            avg = [np.mean([rate(r) for r in sample if r["db"] == d]) for d in grid]
            ax.plot(np.array(grid)/100, avg, color=color, marker=mark, label=label, ms=4, lw=1.9 if arm == MAIN else 1.1)
    for j, (ax, title, line) in enumerate(zip(axes, ("Missed copies (%)", "False among outputs (%)"), (5, 2))):
        ax.axhline(line, color="#394954", lw=.8, dashes=(3, 2))
        ax.set(title=title, xlabel=r"Mean $E_b/N_0$ (dB)", xticks=np.arange(1.8, 3.01, .3))
        ax.set_yscale("symlog", linthresh=.5)
        ticks = [0, .5, 1, 2, 5, 10, 20, 40] if j == 0 else [0, .5, 1, 2, 5, 10, 20]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.grid(alpha=.16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(OUT/"curves.pdf")
    plt.close(fig)


def tails():
    data = list(rows("range", ["control", "cross", "systems", "budget14"]))+list(rows("crowded", []))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), sharey=True, layout="constrained")
    systems = [(campaign.OLD, "048", GRAY), (FIXED, "050", NAVY), (MAIN, "051 · 15 bits", TEAL),
               ("base.rescue", "051 · 14 bits", WARM), ("base.budget", "One · 14 bits", "#864790")]
    for ax, k, db in zip(axes, [300, 320], [300, 350]):
        for arm, label, col in systems:
            g = [r for r in data if r["k"] == k and r["arm"] == arm and r["seed"] == r["bank_seed"]]
            assert len(g) == len({r["seed"] for r in g}) == 32 and all(r["db"] == db for r in g)
            losses = sorted([r["final"]["miss"]*100/k for r in g], reverse=True)
            ax.plot(np.arange(1, 33), losses, color=col, lw=1.35, marker=".", ms=4, label=label)
        ax.axhline(50, color="#394954", lw=.7, dashes=(3, 2))
        ax.set(title=f"{k} users at {db/100:.2f} dB", xlabel="Frame rank, worst first", xticks=[1, 4, 8, 16, 24, 32])
        ax.set_yscale("symlog", linthresh=1.)
        ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 5, 10, 20, 50, 100]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.grid(alpha=.17)
    axes[0].set_ylabel("Missed copies (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.savefig(OUT/"tails.pdf")
    plt.close(fig)


if __name__ == "__main__":
    folds()
    curves()
    tails()
