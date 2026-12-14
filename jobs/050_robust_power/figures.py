"""Figures for the local report. Run with --theory alone before the held-out receiver panels finish."""
from argparse import ArgumentParser
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np

import campaign
import envelope
from power import OUT


INK, BLUE, GOLD, RED = "#18212b", "#135f73", "#ce8013", "#a53839"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.right": False, "axes.spines.top": False, "font.size": 9,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "pdf.fonttype": 42})


def theory():
    p, ref, noise = envelope.design()
    ratio, e, _, _ = envelope.unaware(p, ref, noise)
    k = np.arange(200, 321)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained")
    for db, color in ((1.8, GOLD), (2.5, BLUE), (3.5, RED)):
        l = 150/((k-1)*10**(db/10))
        oracle = np.stack([envelope.adaptive(p, ref, a)[1] for a in l])
        axes[0].plot(k, oracle[:, -1], color=color, lw=1.9, label=f"{db:.1f} dB")
    axes[0].axhline(e[-1], color=INK, ls="--", label="One fixed table", lw=1.3)
    axes[0].legend(fontsize=7.75, ncol=2, frameon=False, loc="upper right")
    axes[0].set(ylim=(.657, .670), xlabel="Active devices", ylabel="Weak packet energy")
    axes[0].set_title("If the transmitter knew the load", loc="left")
    grid = np.linspace(*noise, 401)
    informed = np.array([envelope.adaptive(p, ref, v)[0] for v in grid])
    q = np.max(ref/(grid[:, None, None]+envelope.suffix(p*ref)), axis=1)
    extra = 10*np.log10(grid[:, None]/(e/q-envelope.suffix(p*e))/informed[:, None])
    total = extra.max(1)
    pivot = np.argmin(total)
    for idx, color in [(slice(None, pivot+1), BLUE), (slice(pivot, None), GOLD)]:
        axes[1].plot(grid[idx], total[idx], color=color, lw=1.9)
    axes[1].text(.247, .026, "Strong and middle", color=BLUE, fontsize=8)
    axes[1].text(.445, .012, "Weak", color=GOLD, fontsize=8)
    axes[1].axhline(10*np.log10(ratio), color=INK, ls="--", lw=1.3)
    axes[1].text(.355, .0355, "Worst case 0.0329 dB", ha="center", fontsize=8)
    axes[1].set(xlabel=r"Noise relative to interference $\lambda$", ylabel="Extra $E_b/N_0$ (dB)",
                xlim=(.2, .51), ylim=(-.005, .041))
    axes[1].set_title("Cost of using one table", loc="left")

    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(OUT/"policy.pdf")
    plt.close(fig)


def information(common=False):
    with (OUT/"check-information.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    profiles = ["unaware", "free", "push"]
    plan = campaign.plan("information", profiles)
    labels = ["DEC-38 +24", "048", "Paper 250, 15 bits", "049", "One fixed table",
              "Free fractions", "High peak", "Load + noise known", "Load switch"]
    if common:
        with (OUT/"check-common.jsonl").open() as stream:
            rows.extend(map(json.loads, stream))
        for seed, (k, grid, bank) in campaign.plan("common", ["common"]).items():
            plan[seed][1].update(grid)
        labels.append("Common target")
    scores = []
    ticks = []
    for k, seeds, grid in campaign.by_load(plan):
        group = [r for r in rows if r["k"] == k]
        table, _ = campaign.measured(group, {seed: plan[seed] for seed in seeds})
        db = next(iter(grid.values()))[0]
        ticks.append(f"{k}\n{db/100:.2f} dB")
        names = [*campaign.REFERENCE, *campaign.arms(profiles, both=False), f"oracle_{k}_{db}.matched+cascade",
                 campaign.NEW if k <= 250 else "push.matched+cascade"]
        if common:
            names.append("common.matched+cascade")
        scores.append([[table[seed, name, db] for seed in seeds] for name in names])
    data = np.transpose(scores, (1, 0, 2, 3))
    m = data.mean(axis=2)
    for i, label in enumerate(labels):
        print(label, "miss", np.round(100*m[i, :, 0], 3), "false", np.round(100*m[i, :, 1], 3),
              "severe", data[i, :, :, 4].sum(1).astype(int), "MAE", m[i, :, 6].round(2))
    for j in ([4, 6, 3, 9] if common else [4, 6, 3]):
        for ref in ([2, 4] if j == 9 else [2, 7, 8]):
            diff = 100*(data[j, :, :, :2]-data[ref, :, :, :2])
            # Whole frames, independent strata and pairing within each stratum.
            n, b = diff.shape[:2]
            r = np.random.default_rng(5088).integers(b, size=(10000, n, b))
            sample = diff[np.arange(n)[None, :, None], r].mean(axis=2)
            print(labels[j], "less", labels[ref], "equal-load mean pp", diff.mean((0, 1)).round(3),
                  "95%", np.quantile(sample.mean(1), [.025, .975], axis=0).round(3).ravel(),
                  "miss per load", diff[:, :, 0].mean(1).round(3))
            if j == 4:
                print("95% per load, miss and false pp", np.quantile(sample, [.025, .975], axis=0).round(3))
    fig, ax = plt.subplots(figsize=(7.15, 3.55), layout="constrained")
    colors = LinearSegmentedColormap.from_list("risk", ["#d4eced", "#f7f9fa", "#f5dca5", "#b43b37"])
    ax.imshow(np.maximum(.3, 100*m[:, :, 0]), cmap=colors, norm=LogNorm(vmin=.3, vmax=100), aspect="auto")
    ax.set_xticks(np.arange(len(ticks)), ticks)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=9)
    ax.xaxis.set_ticks_position("top")
    for i, j in np.ndindex(m.shape[:2]):
        miss = 100*m[i, j, 0]
        text = f"{miss:.2f}"+("*" if m[i, j, 1] > .02+1.e-13 else "")
        ax.text(j, i, text, ha="center", va="center", color="white" if miss > 40 else INK,
                fontweight="bold" if miss <= 5 and "*" not in text else "normal", fontsize=9)
    for i in ((3.5, 6.5, 8.5) if common else (3.5, 6.5)):
        ax.axhline(i, lw=1., color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(OUT/"information.pdf")
    plt.close(fig)


def mix():
    """Descriptive traffic mixtures. Keep the same placement model and receiver for all three tables."""
    from curve_stats import verify
    loads = [225, 250, 275, 300, 320]
    arms = [campaign.NEW, "unaware.matched+cascade", campaign.ORIGINAL]
    colors, names = [INK, BLUE, GOLD], ["049", "One fixed table", "Paper 250 powers"]
    q = np.linspace(0., 1., 101)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.05), layout="constrained")
    for ax, files, title in [(axes[0], ["information", "fresh", "fresh-extra"], "Fresh banks"),
                             (axes[1], ["fixed", "fixed-extra"], "One reused bank")]:
        table = {}
        for filename in files:
            with (OUT/f"check-{filename}.jsonl").open() as stream:
                for r in map(json.loads, stream):
                    k, a, s = r["k"], r["arm"], r["seed"]
                    if k not in loads or a not in arms:
                        continue
                    if (s, k, a) in table or r["db"] != campaign.STRESS[k] or r["bank_seed"] != (5005999 if ax is axes[1] else s):
                        raise ValueError("Mismatched mixture panel")
                    table[s, k, a] = verify(r)[[0, 1, 11]]*[100, 100, 1]
        rng = np.random.default_rng(508118)
        sampled = []
        for k in loads:
            seeds = sorted({s for s, j, _ in table if j == k})
            n = len(seeds)
            if n != (12 if ax is axes[1] else 26 if k == 250 else 18):
                raise ValueError("Incomplete mixture panel")
            values = np.array([[table[s, k, a] for a in arms] for s in seeds])
            w = rng.multinomial(n, np.full(n, 1/n), 10000)
            sampled.append(np.einsum("dn,nij->dij", np.insert(w, 0, 1, axis=0)/n, values))
        endpoints = np.stack([np.mean(sampled[:2], 0), np.mean(sampled[2:], 0)])
        risk = endpoints[:, :, :, 0]
        regret = (risk-risk.min(2, keepdims=True)).max(0)
        print(title, "each row gives miss %, false %, seconds")
        for j, name in enumerate(names):
            x = risk[:, 0, j]
            ax.plot(q*100, x[0]+q*(x[1]-x[0]), color=colors[j], lw=2.5 if j == 1 else 1.6, label=name)
            print(name, endpoints[:, 0, j].round(3), "max regret and 95%", round(regret[0, j], 3),
                  np.quantile(regret[1:, j], [.025, .975]).round(3))
        for h in [0., .1, .25, .5, 1.]:
            scores = (1.-h)*risk[0]+h*risk[1]
            print(h, "miss", scores[0].round(3), "bootstrap win fractions",
                  np.bincount(scores[1:].argmin(axis=1), minlength=len(arms))/10000)
        mask = np.argmin(risk[0, 0]+q[:, None]*(risk[1, 0]-risk[0, 0]), axis=1) == 1
        if mask.any():
            ax.axvspan(100*q[mask].min(), 100*q[mask].max(), color=BLUE, alpha=.08, lw=0)
        for j in [0, 2]:
            a, b = risk[:, 0, j]-risk[:, 0, 1]
            if a*b < 0:
                print(names[j], "and fixed intersect at", a/(a-b))
        ax.set_title(title, loc="left")
        ax.set(xlim=(0, 100), xlabel="Crowded settings (%)", yscale="log", ylim=(2, 45))
        ax.minorticks_off()
        ax.set_yticks([2, 3, 5, 8, 12, 20, 40], [2, 3, 5, 8, 12, 20, 40])
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean missed reports (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT/"mix.pdf")
    plt.close(fig)


def receiver_curves():
    from paper_swap import prior
    import collections
    # The paper-style curve is membership risk. Blind curves use the same loss in this picture only.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    blind = [campaign.ORIGINAL, "unaware.matched+cascade", campaign.NEW, campaign.DEC]
    for ax, names, files, limits in [
        (axes[0], blind, ["check-curve", "check-curve-extra"], (1.77, 3.02)),
        (axes[1], ["oz", "fixed"], ["paper-250"], (2.64, 3.75)),
    ]:
        group = collections.defaultdict(list)
        rows = prior() if ax is axes[1] else []
        for file in files:
            with (OUT/(file+".jsonl")).open() as stream:
                rows.extend(map(json.loads, stream))
        for r in rows:
            if r["k"] == 250 and r["arm"] in names:
                group[r["arm"], r["db"]].append(100*r["final"]["membership"]/250)
        for name, color, title, marker in zip(names, [GOLD, BLUE, INK, RED],
                                              ["Paper 250 powers", "One fixed table", "049", "DEC-38 +24"], "os^D"):
            line = sorted((db/100., np.mean(v)) for (arm, db), v in group.items() if arm == name)
            x, y = np.array(line).T
            ax.plot(x, y, marker=marker, ms=3.8, color=color, label=title, lw=1.7)
        ax.axhline(5., color=INK, lw=.75, ls="--")
        ax.set_yscale("log")
        ax.set(xlim=limits, ylim=(.25, 115.), xlabel=r"Mean $E_b/N_0$ (dB)")
        ax.grid(axis="y", alpha=.2)
        ax.minorticks_off()
        ax.set_yticks([.5, 1, 2, 5, 10, 25, 50, 100], [".5", "1", "2", "5", "10", "25", "50", "100"])
    axes[0].set_ylabel("Membership misses (%)")
    axes[0].set_title("Blind, 15 bits except DEC-38", loc="left")
    axes[1].set_title("Reconstruction, 14 bits and true K", loc="left")
    axes[1].plot(2.70, 5., "o", ms=5, color="white", mec=INK, mew=1.3)
    axes[1].text(2.68, 2.3, "Published marker", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(OUT/"receiver-curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--theory", action="store_true")
    parser.add_argument("--common", action="store_true")
    parser.add_argument("--curves", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    theory()
    if not args.theory:
        information(args.common)
    if args.curves:
        receiver_curves()
        mix()
