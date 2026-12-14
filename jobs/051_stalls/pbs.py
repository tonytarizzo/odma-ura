"""Focused Jobs 049–051 comparison. Job 048 is a read-only source of paired K250 controls."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
from itertools import chain
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import panel
from panel import campaign, verify
from receiver import OUT, JOB, ROOT
import cluster
import convolution
import curves

CLUSTER = OUT/"cluster"
GRID = {250: [195, 204, 210, 214, 218, 222, 226, 232, 245],
        300: [275, 290, 300, 310, 320, 335, 355],
        320: [320, 335, 350, 365, 380, 395, 415]}
LEAD = "base.budget"
MAIN = {LEAD: "051 one · 14 original", "original.budget": "051 one · 15 original",
        "unaware.budget": "051 one · 15 fixed", "base.rescue": "051 all · 14 original",
        "unaware.rescue": "051 all · 15 fixed", panel.FIXED: "050 fixed"}
REVIEW = {campaign.NEW: "049", "new.patch": "049 + final check"}
LABELS = {**MAIN, **REVIEW, campaign.DEC: "DEC-38 +24", "base.joint": "048 joint"}
PRIOR = {"dec24": (campaign.DEC, curves.GRID), "joint": ("base.joint", curves.LOWER_GRID),
         "cascade": (campaign.NEW, curves.LOWER_GRID)}


def schedule():
    # Fix the subset before reading any results. Interleave strata in PBS index order.
    paired = [s for s, k in curves.HIGH.items() if k == 250][:64]
    jobs = {}
    for i, seed in enumerate(paired):
        for k, s in ((250, seed), (300, 5150001+2*i), (320, 5150002+2*i)):
            jobs[s] = k, dict.fromkeys(MAIN if k == 250 else MAIN | REVIEW, GRID[k]), s
    return jobs


def sources():
    local = "curves.sh pbs.py panel.py layout.py receiver.py convolution.py convolve.cpp left.cpp refine.py refine.cpp"
    local += " calibrate.py challenge.py README.md"
    return sorted(cluster.sources()+[JOB/f for f in local.split()])


def release():
    return curves.digest(p for p in sources() if p.suffix != ".md")


def bundle():
    CLUSTER.mkdir(parents=True, exist_ok=True)
    dest = CLUSTER/"curves.tar.gz"
    with TemporaryDirectory(dir=CLUSTER) as temp:
        path = Path(temp)/dest.name
        with tarfile.open(path, "w:gz") as stream:
            for item in sources():
                stream.add(item, arcname=item.relative_to(ROOT), recursive=False)
        path.replace(dest)
    print(dest)


def records(directory, code, seed, job, run=False):
    # Only replace 050's block callback in this worker. Its controls still use their original entry points.
    with patch.object(cluster, "study", panel):
        yield from cluster.records(directory, code, seed, job, run=run)


def worker(directory, code, seed, job):
    with TemporaryDirectory() as temp:
        curves.install(Path(temp))
        convolution.compile_kernel(temp)
        convolution.kernel()
        for row in records(directory, code, seed, job, run=True):
            verify(row)


def plot(path, rows):
    with patch.object(cluster, "label", LABELS.__getitem__), patch.object(cluster, "GRID", GRID):
        cluster.plot(path, rows, LEAD)


def prior(seeds):
    """Use a complete stratum or none of it. Never select on completion order or replace a missing seed."""
    _, codes = curves.release(PRIOR)
    grid, paths = {}, {}
    for alias, (name, nodes) in PRIOR.items():
        files = {s: curves.filename(curves.CLUSTER, alias, s, codes[alias], nodes) for s in seeds}
        missing = sum(not path.is_file() for path in files.values())
        if missing:
            print(f"048 {alias} excluded ({missing} files absent). Re-run merge after 048 finishes.")
            continue
        print("048 read-only", alias, codes[alias], len(files), "paired frames")
        paths[alias] = files
        if alias == "cascade":
            grid[name] = grid["new.patch"] = GRID[250]
        else:
            grid[name] = nodes

    def rows():
        with TemporaryDirectory() as tmp:
            if "cascade" in paths:
                curves.install(Path(tmp))
            for alias, files in paths.items():
                name, nodes = PRIOR[alias]
                for s, path in files.items():
                    data = curves.read(path, alias, s, 250, codes[alias], nodes)
                    if alias == "cascade":
                        model = panel.geometry(s, "new")
                        panel.waveforms.check(model)
                    for row in data:
                        if row["db"] not in grid[name]:
                            continue
                        verify(row)
                        parent = dict(row, arm=name, bank_seed=s)
                        yield parent
                        if alias == "cascade":
                            obs, labels = panel.radio.transmit(model, 0, s, 250, row["db"]/100)
                            yield panel.checked(parent, obs, labels, "new.patch")
    return grid, rows()


def merge(directory, code, jobs):
    dest = directory/code
    dest.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        with (path/"summary.txt").open("w") as f, redirect_stdout(f):
            print("Job 051", code, "lead", LEAD)
            for k, seeds, grid in campaign.by_load(jobs):
                group = {s: jobs[s] for s in seeds}
                source = (r for seed, job in group.items() for r in records(directory, code, seed, job))
                if k == 250:
                    extra, cached = prior(seeds)
                    grid = grid | extra
                    group = {s: (k, grid, s) for s in seeds}
                    source = chain(source, cached)
                table, counts = campaign.measured(source, group)
                results.extend(campaign.report(table, counts, k, seeds, grid, LEAD))
                if k in GRID:
                    draws = campaign.resample(list(seeds), table, grid)
                    pairs = [(LEAD, "original.budget"), ("original.budget", "unaware.budget"),
                             (panel.FIXED, "unaware.rescue"), ("unaware.budget", "unaware.rescue")]
                    if campaign.NEW in grid:
                        pairs.append((campaign.NEW, "new.patch"))
                    for a, b in pairs:
                        change = campaign.compare(draws[a], draws[b])
                        print("paired dB", a, "minus", b, change["point"], "95% grid", change["grid"])
        with (path/"nodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        if GRID.keys() <= set(r["k"] for r in results):
            plot(path, results)
        for item in path.iterdir():
            item.replace(dest/item.name)
    print("Analysis", dest)


def main():
    parser = ArgumentParser()
    parser.add_argument("stage", choices=["plan", "manifest", "worker", "merge", "bundle", "smoke"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--release")
    args = parser.parse_args()
    jobs = schedule()
    code = release()
    if args.release is not None and code != args.release:
        raise ValueError("The submitted Job 051 sources changed")
    if args.stage == "plan":
        print(len(jobs), "array tasks and one dependent analysis", code)
        print("All loads:", *MAIN, "  300/320 also:", *REVIEW)
        print("250: reuse completed 048 dec24, joint and cascade (+ short check) at merge, never resubmit them.")
        work = [sum(map(len, grid.values())) for k, grid, bank in jobs.values()]
        shared = sum(len(grid.get("new.patch", [])) for k, grid, bank in jobs.values())
        print(sum(work), "worker outputs,", sum(work)-shared, "full searches before resume,", max(work), "outputs per task at most")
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
        merge(CLUSTER, code, jobs)
    else:
        seed = 5150999
        job = (2, dict.fromkeys(MAIN | REVIEW, [220]), seed)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            worker(path, code, seed, job)
            merge(path, code, {seed: job})
            print("Smoke passed", seed, code)


if __name__ == "__main__":
    main()
