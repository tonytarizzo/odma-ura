"""Render the two independently verified Job 044 merges, including their censoring and grid uncertainty."""
import argparse
import json
from pathlib import Path


NAMES = {"complex_native": "Native, complex magnitude", "real_native": "Native, real magnitude",
         "shortlist_native": "Native, shortlisted chip powers", "transfer38": "Class-aware DEC-38"}


def number(value):
    return "open" if value is None else f"{value:.3f}"


def interval(values):
    return "[" + ", ".join(map(number, values)) + "]"


def render(main, supplement):
    if (main["release"] != supplement["receiver_release"] or main["grid_cdb"] != supplement["grid_cdb"] or
            main["frames_per_energy"] != 256 or supplement["frames_per_energy"] != 256):
        raise ValueError("Merges must describe the same complete frozen 256-geometry experiment")
    shared = ["complex_native", "transfer38"]
    for arm in shared:
        for metric in ("list_crossings", "count_crossings"):
            if main[metric]["thresholds"][arm] != supplement[metric]["thresholds"][arm]:
                raise ValueError(f"Independent merges disagree on {arm}, {metric}")
    lines = ["# K250 matched receiver comparison", "",
             "All four receivers use the same 14-bit, 256-chip, three-power transmitter and the same observations. "
             "The published membership-PUPE target is 5% at approximately 2.70 dB. "
             "Time includes one geometry construction per receiver. Each energy has 256 fresh frames and 64,000 transmitted packets.",
             "", "| Receiver | 5% crossing (dB) | Status | 95% interval, interpolated (dB) | 95% interval, measured brackets (dB) |",
             "|---|---:|---|---|---|"]
    for arm, title in NAMES.items():
        m = supplement if arm == "shortlist_native" else main
        e = m["list_crossings"]["thresholds"][arm]
        lines.append(f"| {title} | {number(e['snr_db'])} | {e['status']} | {interval(e['bootstrap_95_db'])} | "
                     f"{interval(e['grid_aware_95_db'])} |")
    lines.extend(["", "Positive energy savings favor DEC-38. Intervals resample whole geometries across energies and arms.", "",
                  "| Control | Saving (dB) | Paired 95% interval (dB) | Including measured brackets (dB) |", "|---|---:|---|---|"])
    for arm in ("complex_native", "real_native", "shortlist_native"):
        m = supplement if arm == "shortlist_native" else main
        g = m["list_crossings"]["gains"][f"{arm}_minus_transfer38"]
        lines.append(f"| {NAMES[arm]} | {number(g['db_saved_by_second'])} | {interval(g['paired_95_db'])} | "
                     f"{interval(g['grid_aware_paired_95_db'])} |")
    lines.extend(["", "At the published 2.70 dB operating point", "",
                  "| Receiver | Membership misses | Missed copies | False copies | Severe frames | Mean s | 95th percentile s |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm, title in NAMES.items():
        if arm == "shortlist_native":
            c = supplement["cells"]["270"][arm]
            totals, mean, p95 = c, c["time_mean"], c["time_p95"]
        else:
            c = main["cells"]["270"][arm]
            totals, mean, p95 = c["totals"], c["charged_seconds_mean"], c["charged_seconds_p95"]
        lines.append(f"| {title} | {totals['list_misses']:,} | {totals['count_misses']:,} | {totals['false_copies']:,} | "
                     f"{c['severe_frames']} | {mean:.2f} | {p95:.2f} |")
    calibration = main["decision"]["native_calibrated"]
    lines.extend(["", f"The complex native calibration criterion was {'met' if calibration else 'unmet'}. "
                  f"The shortlisted-power reconstruction {'met' if supplement['shortlist_calibrated'] else 'missed'} the same tolerance. "
                  "The criterion requires the interpolated 95% interval to lie within 2.50–2.90 dB. "
                  "The published point has no reported sampling interval. Comparisons to these reconstructed receivers use paired data.",
                  "", f"Primary receiver release `{main['release']}`."])
    return "\n".join(lines) + "\n"


def figure(main, supplement, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    styles = (("#404850", "o"), ("#9a663b", "+"), ("#6d579a", "^"), ("#006d91", "s"))
    fig, (curve, classes) = plt.subplots(1, 2, figsize=(10.0, 4.5), sharey=True, gridspec_kw={"width_ratios": (1.65, 1)})
    grid = main["grid_cdb"]
    for j, ((name, label), (color, marker)) in enumerate(zip(NAMES.items(), styles, strict=True)):
        alternate = name == "shortlist_native"
        source = supplement if alternate else main
        cells = [source["cells"][str(db)][name] for db in grid]
        miss = [c["list_misses"] / source["users_per_energy"] if alternate else c["list_pupe"] for c in cells]
        c = cells[grid.index(270)]
        missed = np.array(c["missed_by_class"] if alternate else c["list_misses_by_class"])
        fraction = 100 * missed / np.asarray(c["sent_by_class"])
        style = dict(color=color, marker=marker, linestyle="none", markersize=5.0,
                     markerfacecolor=color if name == "transfer38" else "none")
        curve.plot(np.asarray(grid) / 100, 100*np.asarray(miss), label=label, **style)
        classes.plot(np.arange(3)+(j-1.5)*.07, fraction, **style)
    curve.plot(2.70, 5, marker="*", color="#b72b69", markersize=10, linestyle="none", label="Özates et al., Fig. 3")
    for ax in (curve, classes):
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-.08, 115)
        ticks = (0, 1, 5, 20, 50, 100)
        ax.set_yticks(ticks, labels=[str(v) for v in ticks])
        ax.grid(axis="y", which="major", alpha=.20)
        ax.axhline(5, color="#626262", lw=.8, ls="--", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    curve.set(title="Across measured energies", xlabel=r"$E_b/N_0$ (dB)", ylabel="Transmitted reports missed (%)")
    classes.set(title="By transmit power at 2.70 dB", xlabel="Packet energy / average energy", xlim=(-.35, 2.35))
    classes.set_xticks(range(3), labels=["0.64", "0.92", "1.44"])
    handles, labels = curve.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.085, right=.98, bottom=.25, top=.90, wspace=.14)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).resolve().parents[2] / "results/dec44_matched")
    args = parser.parse_args()
    merged = [json.loads((args.results / path).read_text()) for path in ("analysis.json", "tin_confirm/analysis.json")]
    output = args.results / "matched_readback.md"
    report = render(*merged)
    if output.exists() and output.read_text() != report:
        raise ValueError("A different readback already exists")
    output.write_text(report)
    figure(*merged, args.results / "matched_pupe.pdf")
    print(output)
