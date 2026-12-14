"""Job 050. Independent paired curves, including stress loads absent from Job 048."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

import campaign
from campaign import study, trials
from power import JOB, ROOT, OUT, verify, powers
import curves

CLUSTER = OUT/"cluster"
GRID = {225: [150, 160, 170, 175, 180, 185, 190, 195, 200, 210, 220, 230, 240, 250, 260, 275, 290],
        250: [180, 190, 200, 205, 210, 215, 220, 225, 230, 235, 240, 245, 250, 260, 270, 280, 290, 300],
        275: [210, 220, 230, 240, 245, 250, 255, 260, 265, 270, 280, 290, 300, 310, 320, 340],
        300: list(range(250, 401, 10)), 320: list(range(300, 461, 10))}
CONTROL = [*campaign.REFERENCE, "new.matched+wide"]


def schedule(profiles):
    if not profiles or len(set(profiles)) != len(profiles) or set(profiles) & {"new", "original"}:
        raise ValueError("Expected distinct challengers")
    for profile in profiles:
        powers(profile)
    names = [*CONTROL, *campaign.arms(profiles)]
    # The adjacent loads have overlapping energies with the primary comparison.
    high = [k for i in range(64) for k in [225, 250, 275, 300, 320]+([249 if i%4 == 0 else 251] if i%2 == 0 else [])]
    low = [0, 1, 2, 4, 10]*16+[50, 100, 150, 200]*8
    def nodes(k):
        if k in GRID:
            return GRID[k]
        if k in (249, 251):
            return [200, 210, 220, 230, 250, 270, 290]
        return [220]
    return campaign.exercise(5050001, high+low, {k: dict.fromkeys(names, nodes(k)) for k in set(high+low)})


def sources():
    extra = "curves.sh cluster.py campaign.py diagnose.py power_trials.py power.py contact.py chip_bank.py envelope.py integer_optimum.py README.md"
    return sorted(curves.sources()+[JOB/p for p in extra.split()])


def release(profiles):
    digest = curves.digest([p for p in sources() if p.suffix != ".md"])
    return hashlib.sha256((digest+json.dumps(profiles)).encode()).hexdigest()


def bundle():
    CLUSTER.mkdir(parents=True, exist_ok=True)
    dest = CLUSTER/"curves.tar.gz"
    with TemporaryDirectory(dir=CLUSTER) as temp:
        path = Path(temp)/dest.name
        with tarfile.open(path, "w:gz") as stream:
            for item in sources():
                stream.add(item, arcname=item.relative_to(ROOT), recursive=False)
        path.replace(dest)
    print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())


def records(directory, code, seed, job, run=False):
    k, grid, bank = job
    for task in trials.jobs(grid, {seed: k}):
        sub = task[-1]
        paths = {a: curves.filename(directory, a, seed, code, nodes) for a, nodes in sub.items()}
        missing = {a: sub[a] for a, path in paths.items() if not path.exists()}
        if run and missing:
            rows = study.block((seed, k, task[2], missing, bank))
            for name in missing:
                path = paths[name]
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as temp:
                    partial = Path(temp)/path.name
                    with partial.open("x") as f:
                        for row in rows:
                            if row["arm"] == name:
                                print(json.dumps(dict(row, release=code, host=socket.gethostname()), allow_nan=False), file=f)
                    curves.read(partial, name, seed, k, code, sub[name])
                    os.link(partial, path)
                print("Finished", seed, name, len(sub[name]), flush=True)
        for name, path in paths.items():
            for row in curves.read(path, name, seed, k, code, sub[name]):
                if row["bank_seed"] != bank:
                    raise ValueError("Mismatched public bank")
                yield row


def worker(directory, code, seed, job):
    with TemporaryDirectory() as temp:
        curves.install(Path(temp))
        for row in records(directory, code, seed, job, run=True):
            verify(row)


def label(name):
    if name in CONTROL:
        return ["DEC-38 +24", "048", "Paper 250 · 15 bits", "049", "049 · wide"][CONTROL.index(name)]
    profile, _, method = name.partition(".")
    profile = {"unaware": "One fixed table", "exact": "Exact bank"}.get(profile, profile)
    return profile+(" · full" if "+" in method else " · fitted")


def plot(directory, rows, lead):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(GRID), figsize=(16, 6), sharey="row", layout="constrained")
    for j, k in enumerate(GRID):
        for name in dict.fromkeys(r["name"] for r in rows):
            data = [r for r in rows if r["k"] == k and r["name"] == name]
            for ax, metric in zip(axes[:, j], ("miss", "false")):
                ax.plot([r["db"] for r in data], [100*r[metric] for r in data], ".-", label=label(name),
                        lw=2.5 if name == lead else 1.)
        for ax, target in zip(axes[:, j], (5, 2)):
            ax.axhline(target, ls="--", color="k", lw=.8)
            ax.grid(alpha=.2)
            ax.set_yscale("symlog", linthresh=.5)
            ax.set_yticks([0, .5, 2, 5, 20, 100], ["0", "0.5", "2", "5", "20", "100"])
        axes[0, j].set_title(f"{k} active")
        axes[1, j].set_xlabel("Mean Eb/N0 (dB)")
    axes[0, 0].set_ylabel("Missed reports (%)")
    axes[1, 0].set_ylabel("False among outputs (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(directory/"curves.pdf")
    fig.savefig(directory/"curves.png", dpi=160)
    plt.close(fig)


def merge(directory, code, jobs, lead):
    dest = directory/code
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        with (path/"summary.txt").open("w") as f, redirect_stdout(f):
            print("Job 050", code, "lead", lead)
            for k, seeds, grid in campaign.by_load(jobs):
                group = {s: jobs[s] for s in seeds}
                source = (r for seed, job in group.items() for r in records(directory, code, seed, job))
                table, counts = campaign.measured(source, group)
                results.extend(campaign.report(table, counts, k, seeds, grid, lead))
        with (path/"nodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        if GRID.keys() <= set(r["k"] for r in results):
            plot(path, results, lead)
        for item in path.iterdir():
            item.replace(dest/item.name)
    print("Analysis", dest)


def main():
    parser = ArgumentParser()
    parser.add_argument("stage", choices=["plan", "manifest", "worker", "merge", "bundle", "smoke"])
    parser.add_argument("--profiles", nargs="+", required=True)
    parser.add_argument("--release")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    jobs = schedule(args.profiles)
    code = release(args.profiles)
    lead = campaign.arms(args.profiles)[1]
    if args.release is not None and code != args.release:
        raise ValueError("The submitted Job 050 sources changed")
    if args.stage == "plan":
        print(len(jobs), "array tasks and one dependent analysis", code)
        print("Arms", *next(iter(jobs.values()))[1])
        work = [sum(map(len, grid.values())) for k, grid, bank in jobs.values()]
        print(sum(work), "decisions,", max(work), "maximum per task")
        for k, seeds, grid in campaign.by_load(jobs):
            print(k, len(seeds), "frames", next(iter(grid.values())))
    elif args.stage == "manifest":
        print(len(jobs), code)
    elif args.stage == "bundle":
        bundle()
    elif args.stage == "worker":
        if not 1 <= args.index <= len(jobs) or args.release is None:
            raise ValueError("Expected submitted release and valid PBS index")
        seed = list(jobs)[args.index-1]
        worker(CLUSTER, code, seed, jobs[seed])
    elif args.stage == "merge":
        merge(CLUSTER, code, jobs, lead)
    else:
        seed = next(s for s, (k, _, _) in jobs.items() if k == 2)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            worker(path, code, seed, jobs[seed])
            merge(path, code, {seed: jobs[seed]}, lead)
            print("Smoke passed", seed, code)


if __name__ == "__main__":
    main()
