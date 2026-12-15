"""One cold-frame study, paired with fresh and archived controls. Only the wrapper submits."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
import sys
from types import SimpleNamespace
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import panel
from panel import campaign, verify
from receiver import OUT, JOB, ROOT
import cluster
import convolution
import curves

BLIND = JOB.parent/"052_blind_noise"
sys.path.insert(0,str(BLIND))
import basis
import sweep
from evidence import print_curve

CLUSTER = OUT/"cluster"
GRID = {250:[195,207,215,225,245], 300:[260,280,300,315,340], 320:[310,335,350,375,400]}
LEAD,CAL,SECOND = sweep.BLIND,sweep.CAL,sweep.DIVERSE
OLD = "base.budget"
LABELS = {LEAD:"Blind", SECOND:"Blind + conditional path", CAL:"Same, supplied variance", OLD:"051 original, supplied variance",
          "dec24":"DEC-38 +24", "joint":"048", "cascade":"049", "oz":"Local paper receiver, true K"}
PRIOR = {"dec24":curves.GRID, "joint":curves.LOWER_GRID, "cascade":curves.LOWER_GRID, "oz":curves.PAPER_GRID}


def schedule():
    # Hold out the first 48 cached 250-user banks already used locally.
    paired = [s for s,k in curves.HIGH.items() if k==250][48:80]
    jobs = {}
    for i,seed in enumerate(paired):
        for k,s in ((250,seed),(300,5150001+2*i),(320,5150002+2*i)):
            jobs[s] = k,dict.fromkeys((SECOND,CAL if k==250 else OLD),GRID[k]),s
    return jobs


def sources():
    local = "curves.sh pbs.py panel.py layout.py receiver.py convolution.py convolve.cpp left.cpp refine.py refine.cpp"
    local += " calibrate.py challenge.py light.py README.md"
    more = "blind.py experiment.py peaks.py evidence.py trim.py basis.cpp basis.py physical_score.py stable.py sweep.py precision.py"
    return sorted(cluster.sources()+[JOB/f for f in local.split()]+[BLIND/f for f in more.split()])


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


def first_path(row):
    from curve_stats import truth
    if row["arm"]!=SECOND or not 0<=row["extra_seconds"]<row["seconds"]:
        raise ValueError("Expected a timed conditional comparison")
    old = dict(row,arm=LEAD,seconds=row["seconds"]-row["extra_seconds"],action=row["entry"])
    old["final"] = sweep.radio.score(truth(row["seed"],row["k"])[0],dict(old["action"]))
    if "shift" in row:
        old.update(row["entry_stats"])
        if row["action"]!=row["entry"] and (row["action"]!=row["alternative"] or row["final"]["length"]<=old["final"]["length"]):
            raise ValueError("Inconsistent conditional action")
    elif row["entry"]!=row["action"]:
        raise ValueError("Unexpected change without a retry")
    verify(old)
    return old


def records(directory, code, seed, job, run=False):
    def block(task):
        s,k,_,grid,bank = task
        if OLD in grid:
            if len(grid)!=1:
                raise ValueError("Expected a separate reference profile")
            return panel.block(task)
        return sweep.block((s,(k,grid,bank)))

    with patch.object(cluster,"study",SimpleNamespace(block=block)):
        for row in cluster.records(directory,code,seed,job,run=run):
            if row["arm"]==SECOND:
                yield first_path(row)
            yield row


def worker(directory, code, seed, job):
    with TemporaryDirectory() as tmp:
        curves.install(Path(tmp))
        basis.build(tmp)
        convolution.compile_kernel(tmp)
        for row in records(directory,code,seed,job,run=True):
            verify(row)


def prior(seeds):
    """Read each cached arm for all selected seeds or none. Never select in completion order."""
    _,codes = curves.release(PRIOR)
    for arm,nodes in PRIOR.items():
        files = {s:curves.filename(curves.CLUSTER,arm,s,codes[arm],nodes) for s in seeds}
        missing = sum(not p.is_file() for p in files.values())
        if missing:
            print(f"048 {arm} excluded ({missing} files absent). Re-run merge after retrieval.")
            continue
        print("048 read-only",arm,codes[arm],len(files),"paired frames")
        for s,path in files.items():
            for row in curves.read(path,arm,s,250,codes[arm],nodes):
                verify(row)
                yield dict(row,bank_seed=s)


def plot(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(2,len(GRID),figsize=(14,6),sharey="row",layout="constrained")
    for col,k in enumerate(GRID):
        for index,(name,label) in enumerate(LABELS.items()):
            nodes = [r for r in rows if r["k"]==k and r["name"]==name]
            if not nodes:
                continue
            for ax,key in zip(axes[:,col],("miss","false")):
                ax.plot([r["db"] for r in nodes],[100*r[key] for r in nodes],".-",color=f"C{index}",
                        label=label,lw=2.5 if name==LEAD else 1.2)
        for ax,limit in zip(axes[:,col],(5,2)):
            ax.axhline(limit,ls="--",color="0.3",lw=.8)
            ax.set_yscale("symlog",linthresh=.5)
            ax.set_yticks([0,.5,2,5,20,100],["0","0.5","2","5","20","100"])
            ax.grid(alpha=.2)
        axes[0,col].set_title(f"{k} active")
        axes[1,col].set_xlabel("Mean Eb/N0 (dB)")
    axes[0,0].set_ylabel("Missed reports (%)")
    axes[1,0].set_ylabel("False among outputs (%)")
    lines = {line.get_label():line for ax in axes[0] for line in ax.lines if line.get_label() in LABELS.values()}
    fig.legend(lines.values(),lines.keys(),loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(path/"curves.pdf")
    fig.savefig(path/"curves.png",dpi=150)
    plt.close(fig)


def merge(directory, code, jobs):
    dest = directory/code
    dest.mkdir(parents=True,exist_ok=True)
    results = []
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        with (path/"summary.txt").open("w") as f, redirect_stdout(f):
            print("Job 051",code,"lead",LEAD,"positive dB difference means worse")
            for k,seeds,grid in campaign.by_load(jobs):
                rows = [r for s in seeds for r in records(directory,code,s,jobs[s])]
                if k==250:
                    rows.extend(prior(seeds))
                extra = [r for r in rows if r["arm"]==SECOND and "shift" in r]
                print(k,"extra paths, changed",len(extra),sum(r["action"]!=r["entry"] for r in extra))
                print_curve(rows,list(seeds),LEAD,CAL if CAL in grid else OLD)
                for name in dict.fromkeys(r["arm"] for r in rows):
                    for db in sorted({r["db"] for r in rows if r["arm"]==name}):
                        sub = [r for r in rows if (r["arm"],r["db"])==(name,db)]
                        x = np.stack([verify(r) for r in sub])
                        results.append(dict(k=k,db=db/100,name=name,n=len(x),miss=x[:,0].mean(),false=x[:,1].mean(),
                                            severe=x[:,4].mean(),mae=x[:,6].mean(),seconds=x[:,11].mean(),
                                            p95=np.quantile(x[:,11],.95),
                                            noise_mae=np.mean([abs(r["relative"]-1) for r in sub]) if name in (LEAD,SECOND) else ""))
        with (path/"nodes.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        if set(GRID) == {r["k"] for r in results}:
            plot(path,results)
        for item in path.iterdir():
            item.replace(dest/item.name)
    print("Analysis",dest)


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
        print("250 reuses complete paired 048 results at merge. No archived searches are rerun.")
        work = [sum(map(len,g.values())) for _,g,_ in jobs.values()]
        print(sum(work),"primary calls,",max(work),"per task, plus at most one conditional path per blind call.")
        print("The primary blind curve is extracted from the same run.")
        for k,seeds,grid in campaign.by_load(jobs):
            print(k,len(seeds),"frames",*grid,GRID[k])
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
        job = (2, dict.fromkeys((SECOND,CAL,OLD),[220,240]), seed)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            worker(path, code, seed, job)
            worker(path, code, seed, job)
            merge(path, code, {seed: job})
            print("Smoke passed", seed, code)


if __name__ == "__main__":
    main()
