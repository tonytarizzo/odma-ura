"""One PBS index per public bank, one immutable result per selected system. Run via curves.sh."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from paired import JOB, ROOT, OUT, evaluate, fast_scl, make_bank, schedule
from curve_stats import audit, verify

JOINT = JOB.parent/"049_joint_design"
sys.path.insert(0, str(JOINT))
import panels
import trials

CLUSTER = OUT/"cluster"
DESIGNS = {"rescue": panels.RESCUE, "adapted": panels.ADAPTED, "redesign": panels.JOINT,
           "wide": panels.WIDE, "cascade": panels.FINAL, "power14": "bridge.matched"}
LABELS = {"known": "045 · DEC-38, true K", "dec6": "045 · DEC-38 +6", "dec12": "045 · DEC-38 +12",
          "dec24": "045 · DEC-38 +24", "regions": "046 · Class tracking +6", "guard": "047 · One discrete rival +6",
          "oz": "045 · Özates-style, true K",
          "occupancy_model": "048 · Recalibrated occupancy", "structure": "048 · Polar sign feedback",
          "law": "048 · Moment matching", "double": "048 · Two discrete rivals", "maxent": "048 · 64-state sign feedback",
          "joint": "048 · Joint odds and signs", "joint_sign": "048 · Recalibrated signs", "joint38": "048 · 64-state joint",
          "joint_rank": "048 · Code-aware ranking", "joint_test": "048 · Active alternative",
          "joint2": "048 · Two soft updates", "joint12": "048 · Joint odds and signs +12"}
LABELS.update(rescue="045 · 049 review", adapted="049 · DEC-38 +24", redesign="049 · 048 signs and odds",
              wide="049 · Wide search", cascade="049 · Full review", power14="14b · New power")
EXTRA = {"maxent": ("structure",), "double": ("mixture",),
         **dict.fromkeys((name for name in LABELS if name.startswith("joint")), ("feedback", "structure", "occupancy_model"))}
GRID = sorted({210, 220, 225, 235, 245, 255, 265, 275, 290, 300, 310, 320, 330, 340} | set(range(230, 281, 2)))
LOWER_GRID = sorted(set(range(160, 200, 5)) | {200, 205, 215, 225, 235, 245, 255, 265, 270, 275, 285, 300, 320, 340} | set(range(200, 261, 2)))
LOADS = [k for i in range(16) for k in [250, 250, 225, 250, 250]*4+[249+2*(i%2)]]
HIGH = dict(enumerate(LOADS, 4810001))
LOW = dict(enumerate([0, 1, 2, 4, 10]*64, 4820001))
PAPER_GRID = [240, 250, 265, 270, 280, 290, 300, 310, 315, 320, 325, 330, 335, 340, 350, 360, 370, 380, 400]


def sources():
    paths = [ROOT/p for p in ("README.md", "AGENTS.md", "pyproject.toml", "uv.lock")]
    for package in ("framework", "baselines", "src", "benchmarks"):
        paths.extend((ROOT/package).rglob("*.py"))
    files = {"037_polar_tractable": "rollback_frames.py rollback_progressive.py rollback_rescue.py",
             "039_polar_paper": "paper_curve.py paper_curve_analysis.py paper_quadrature.py",
             "044_polar_matched": "transfer.py physical.py study.py tin_control.py tin_control.md",
             "046_unknown_load": "class_receiver.py design.py fast_scl.cpp fast_scl.py radio.py sparse.py trial.py",
             "047_overlap": "search.py reference.py placement.py",
             "049_joint_design": "panels.py trials.py waveforms.py code_design.py residual.py screen.py"}
    for directory, names in files.items():
        paths.extend(JOB.parent/directory/name for name in names.split())
    paths.extend(JOB.glob("*.py"))
    return sorted(paths + [JOB/"curves.sh", JOB/"README.md"])


def digest(paths):
    h = hashlib.sha256()
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular source: {path}")
        h.update(str(path.relative_to(ROOT)).encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def release(arms):
    paths = sources()
    # Keep the submitted snapshot fixed, but appending a new arm need not rerun incumbent decoders.
    common = [p for p in paths if (p.parent not in (JOB, JOINT) and p.suffix not in (".md", ".sh")) or p.name == "paired.py"]
    codes = {}
    for name in arms:
        modules = () if name in ("known", "dec6", "dec12", "dec24", "regions", "guard", "oz") else EXTRA.get(name, (name,))
        files = [JOB/(module+".py") for module in modules]
        if name in DESIGNS:
            files = [p for p in paths if p.parent == JOINT] + [JOB/(module+".py") for module in EXTRA["joint"]]
        codes[name] = digest(common+files)
        if name in DESIGNS:
            codes[name] = hashlib.sha256((codes[name]+"/"+DESIGNS[name]).encode()).hexdigest()
    return digest([p for p in paths if p.suffix != ".md"]), codes


def bundle(arms):
    CLUSTER.mkdir(parents=True, exist_ok=True)
    target = CLUSTER/"curves.tar.gz"
    with TemporaryDirectory(dir=CLUSTER) as d:
        temp = Path(d)/target.name
        with tarfile.open(temp, "w:gz") as archive:
            for path in sources():
                archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
        temp.replace(target)
    print(target, hashlib.sha256(target.read_bytes()).hexdigest(), *arms)


def install(directory):
    """Build a private binary on the compute node. Verify against the locked NumPy implementation."""
    fast_scl.BINARY = directory/"scl.so"
    flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        flags.extend(["-nostdinc++", "-isystem", sdk+"/usr/include/c++/v1"])
    subprocess.run([os.environ.get("CXX", "c++"), *flags, fast_scl.SOURCE, "-o", fast_scl.BINARY], check=True)
    rng = np.random.default_rng(48017)
    for cls, width in ((fast_scl.RepetitionPolarCode, 128), *((fast_scl.PolarCode, t) for t in (128, 512, 4096))):
        code = cls(86, 256, 16, width)
        x = code.encode(rng.integers(2, size=86, dtype=np.uint8))
        llr = 3.*(1.-2.*x)+rng.normal(size=256)*2.
        for cur in (code, cls(102, 256, 0, width)):
            a, v = cur.decode_list(llr)
            b, w = fast_scl.decode_list(cur, llr)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(v, w, rtol=1e-12, atol=1e-11)
    fast_scl.install()


def filename(directory, name, seed, code, dbs):
    grid = hashlib.sha256(bytes(str(dbs), "ascii")).hexdigest()[:10]
    return directory/"records"/f"{name}-{code[:16]}-{grid}"/f"{seed}.jsonl"


def read(path, name, seed, k, code, dbs):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(dbs) or sorted(r["db"] for r in rows) != sorted(dbs):
        raise ValueError(f"Missing or repeated grid points in {path}")
    for row in rows:
        if (row["arm"], row["seed"], row["k"], row["release"]) != (name, seed, k, code):
            raise ValueError(f"Unexpected result in {path}")
    return rows


def worker(directory, arms, codes, seed, k, grid):
    tasks, rows, paths = {}, {}, {}
    for name in arms:
        dbs = grid[name] if isinstance(grid, dict) else grid
        path = paths[name] = filename(directory, name, seed, codes[name], dbs)
        if path.exists():
            for row in read(path, name, seed, k, codes[name], dbs):
                verify(row)
        else:
            tasks[name] = dbs
            rows[name] = []
    banks, first = {}, {}
    for name, db in schedule(tasks, seed):
        profile = DESIGNS[name].split(".")[0] if name in DESIGNS else "regions" if name == "regions" else "base"
        if profile not in banks:
            if profile in ("base", "regions"):
                banks[profile] = make_bank(seed, profile == "regions")
            else:
                start = perf_counter()
                model = trials.waveforms.geometry(seed, profile)
                banks[profile] = model, perf_counter()-start
                trials.waveforms.check(model)
        if name in ("redesign", "wide", "cascade"):
            # Same fitted first pass. Charge its full runtime to each independent continuation.
            if db not in first:
                first[db] = trials.evaluate(banks[profile], seed, k, db, panels.JOINT)
            row = first[db]
            if name != "redesign":
                obs, labels = trials.radio.transmit(banks[profile][0], 0, seed, k, db/100)
                row = trials.branch(obs, labels, row, DESIGNS[name])
            row = dict(row, arm=name)
        elif name in DESIGNS:
            row = trials.evaluate(banks[profile], seed, k, db, DESIGNS[name])
            row["arm"] = name
        else:
            row = evaluate(banks[profile], seed, k, db, name)
        verify(row)
        rows[name].append(dict(row, release=codes[name], host=socket.gethostname()))
        if len(rows[name]) == len(tasks[name]):
            path = paths[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                partial = Path(tmp)/path.name
                partial.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows[name]))
                os.link(partial, path)
            print("Completed", seed, name, len(tasks[name]), flush=True)


def merge(directory, arms, codes, loads, grid, reported=None):
    plan = grid if isinstance(grid, dict) else dict.fromkeys(arms, grid)

    def rows():
        for seed, k in loads.items():
            for name in arms:
                path = filename(directory, name, seed, codes[name], plan[name])
                for row in read(path, name, seed, k, codes[name], plan[name]):
                    if name in ("wide", "cascade"):
                        count = row["rescue"]["reported"]
                        if type(count) is not int or not 0 <= count <= trials.radio.MAX_K:
                            raise ValueError(f"Invalid reported total in {path}")
                        if reported is not None:
                            reported[seed, name, row["db"]] = count
                    yield row
    return audit(rows(), plan, loads)


def main():
    p = ArgumentParser()
    p.add_argument("mode", choices=["manifest", "plan", "bundle", "smoke", "worker", "merge"])
    p.add_argument("--arms", nargs="+", choices=LABELS, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--release")
    a = p.parse_args()
    if len(set(a.arms)) != len(a.arms) or not {"known", "dec6", "dec12", "guard"} <= set(a.arms):
        p.error("Expected unique systems including the three baselines and guard")
    version, codes = release(a.arms)
    grid = dict.fromkeys(a.arms, GRID)
    for name in grid:
        if name == "oz":
            grid[name] = PAPER_GRID
        elif name in DESIGNS or name == "joint":
            grid[name] = LOWER_GRID
    if a.mode == "manifest":
        print(len(HIGH), version)
    elif a.mode == "plan":
        print(version, len(HIGH), "tasks", Counter(HIGH.values()), len(GRID), "energies", np.array(GRID)/100)
        print("Joint and 049 grid", len(LOWER_GRID), "energies", np.array(LOWER_GRID)/100)
        print("Sparse checks at 2.50 dB", Counter(LOW.values()))
        for name in a.arms:
            print(name, LABELS[name])
        if "oz" in a.arms:
            print("Reconstruction only", np.array(PAPER_GRID)/100)
        print("Total receiver decisions before reuse", len(HIGH)*sum(map(len, grid.values()))+len(LOW)*len(a.arms))
    elif a.mode == "bundle":
        bundle(a.arms)
    elif a.mode == "smoke":
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            install(directory)
            for seed, k in ((4800091, 250), (4800092, 1), (4800093, 0)):
                worker(directory, a.arms, codes, seed, k, [250])
                worker(directory, a.arms, codes, seed, k, [250])
                assert len(merge(directory, a.arms, codes, {seed: k}, [250])) == len(a.arms)
        print("Compiler, full paired runs, readback and reuse passed")
    elif a.release != version:
        raise ValueError("Source changed since submission. Use the original bundle.")
    elif a.mode == "worker":
        if not 1 <= a.index <= len(HIGH):
            p.error("Invalid array index")
        with TemporaryDirectory() as tmp:
            install(Path(tmp))
            for loads, dbs in ((HIGH, grid), (LOW, [250])):
                if a.index <= len(loads):
                    seed = list(loads)[a.index-1]
                    worker(CLUSTER, a.arms, codes, seed, loads[seed], dbs)
    else:
        from plot_curves import write
        reported = {}
        high = merge(CLUSTER, a.arms, codes, HIGH, grid, reported)
        low = merge(CLUSTER, a.arms, codes, LOW, [250], reported)
        write(CLUSTER/"analysis", {name: LABELS[name] for name in a.arms}, high, HIGH, grid, low, LOW, reported=reported)


if __name__ == "__main__":
    main()
