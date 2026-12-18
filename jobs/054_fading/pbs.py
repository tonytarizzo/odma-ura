"""Shared SCL build and historical local replication only. Active PBS plan lives in final54.py."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import fading as f
import compare
import summary

# Separate brackets avoid repeating expensive failed pilot decodes deep below the transition.
# Overlap at each published marker. Fixed and equal-energy 054 always have identical grids.
GRIDS = {
    100:((-5.9,-5.6,-5.45,-5.3,-5.),(-5.9,-5.6,-5.45,-5.3,-5.)),
    150:((-5.75,-5.5,-5.25,-5.),(-5.5,-5.25,-5.,-4.75,-4.5)),
    200:((-5.6,-5.35,-5.1,-4.85,-4.6),(-5.1,-4.85,-4.6,-4.35,-4.1)),
    250:((-5.3,-5.1,-4.9,-4.7,-4.3,-4.),(-4.7,-4.3,-4.15,-4.,-3.8,-3.6)),
    300:((-4.1,-3.9,-3.7,-3.5,-3.3,-3.),(-3.3,-3.,-2.75,-2.5,-2.25,-2.)),
}
FRAMES = {100:16,150:16,200:16,250:24,300:32}


def points(k,grids):
    blind,pilot = grids
    return [(3200,k,8,db,"rayleigh",arms) for grid,arms in ((blind,("half","equal")),(pilot,("paper",))) for db in grid]


def schedule(start=5470001):
    jobs = []
    for k,grid in GRIDS.items():
        for _ in range(FRAMES[k]):
            seed = start+len(jobs)
            jobs.append((seed,seed,points(k,grid)))
    return jobs


def release():
    files = [f.JOB/file for file in ("curves.sh","pbs.py","fading.py","pilot.py","study.py","summary.py","compare.py",
                                     "paper.py","diagnose.py")]
    files += [f.ROOT/file for file in ("uv.lock","pyproject.toml","jobs/046_unknown_load/fast_scl.cpp",
              "jobs/046_unknown_load/fast_scl.py","baselines/polar.py","baselines/odma_polar.py",
              "framework/polar_fast_scl.py","framework/polar_repetition_scl.py")]
    return sha256(b"".join(sha256(path.read_bytes()).digest() for path in files)).hexdigest()


def build(directory):
    compiler = f.fast_scl
    compiler.BINARY = Path(directory)/"fast_scl.so"
    # The older job uses fixed workspace for 512 leaves and 9 branch levels.
    # Build a private 1024-leaf copy, keeping its traversal and metric arithmetic identical.
    source = compiler.SOURCE.read_text()
    for old,new in (("zero[512], one[512]","zero[1024], one[1024]"),("mode[1024]","mode[2048]"),
                    ("links(new int[19*limit])","links(new int[21*limit])")):
        if source.count(old)!=1:
            raise RuntimeError("Review upstream SCL workspace sizes before rebuilding")
        source = source.replace(old,new)
    wide = Path(directory)/"scl1024.cpp"
    wide.write_text(source)
    flags = ["-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun","--show-sdk-path"],text=True).strip()
        flags.extend(["-nostdinc++","-isystem",sdk+"/usr/include/c++/v1"])
    subprocess.run([os.environ.get("CXX","c++"),*flags,wide,"-o",compiler.BINARY],check=True)
    compiler._kernel.cache_clear()
    compiler.wide = compiler._kernel()


def read(dest,task):
    path = dest/f"{task[0]}.json"
    return compare.check(json.loads(path.read_text()),*task)


def merge(dest,jobs):
    rows = [row for task in jobs for row in read(dest,task)]
    nodes,_,thresholds = summary.summarize(rows,dest,verbose=False)
    if {r["k"] for r in rows}==set(compare.MARKERS):
        from diagnose import plot
        plot(nodes,thresholds,dest)
    print(dest,len(rows),"decisions",len(nodes),"energy nodes")


def local_folder():
    parent = compare.OUT/"confirmation"
    # Historical design.md comparison predates the new cluster driver. Its results remain read-only.
    archive = parent/"ec744dde54358868be8ad6bcfc19db2af5bf3df2c05bb1b392b751e21bc2ef1a"
    current = parent/release()
    return current if current.is_dir() or not archive.is_dir() else archive


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("local","local_merge"))
    args = parser.parse_args()
    jobs = schedule()
    if args.stage=="local":
        from concurrent.futures import ProcessPoolExecutor
        dest = compare.OUT/"confirmation"/release()
        dest.mkdir(exist_ok=True,parents=True)
        work = [(dest/f"{task[0]}.json",*task) for task in jobs]
        with ProcessPoolExecutor(3,initializer=compare.build_worker) as pool:
            for seed,elapsed in pool.map(compare.trial,work):
                print(seed,elapsed,flush=True)
    else:
        dest = local_folder()
    merge(dest,jobs)
