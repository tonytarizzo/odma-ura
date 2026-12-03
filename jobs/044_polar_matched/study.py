"""Matched geometry-level trials. Energies on disk and in plans are hundredths of a dB."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/dec44_matched"
sys.path.insert(0, str(ROOT / "jobs/039_polar_paper"))
from paper_curve import digest, score
from paper_curve_analysis import crossing

ARMS = ("complex_native", "real_native", "transfer38")
SCOUT = range(1144000, 1144012)
CONFIRM = range(1144100, 1144356)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(obj, handle, allow_nan=False)
        tmp = Path(handle.name)
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise RuntimeError(f"Concurrent submission attempted to replace {path}")
    finally:
        tmp.unlink()


def release():
    # Hash the actual local receiver sources and the job's numerical contract across platforms.
    names = {HERE / name for name in ("study.py", "transfer.py", "physical.py")}
    for directory in ("framework", "baselines"):
        names.update((ROOT / directory).glob("*.py"))
    for name in ("paper_curve.py", "paper_curve_analysis.py", "paper_quadrature.py"):
        names.add(ROOT / "jobs/039_polar_paper" / name)
    sha = hashlib.sha256()
    for path in sorted(names):
        sha.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def path(seed, db):
    return OUT / ("scout" if seed in SCOUT else "confirm") / str(seed) / f"{db}.json"


def summary(labels, pairs, group):
    counts = dict(pairs)
    metrics = score(labels, counts)
    for key, words in (("sent_by_class", labels), ("missed_by_class", [w for w in labels if w not in counts])):
        classes = Counter(group[w >> 86] for w in words)
        metrics[key] = [int(classes[i]) for i in range(3)]
    return metrics


def check(row, seed, db, version):
    if (row["seed"], row["db"], row["release"]) != (seed, db, version) or set(row["arms"]) != set(ARMS):
        raise ValueError(f"Wrong trial/release at {seed}, {db}")
    labels = row["labels"]
    if len(labels) != 250 or len(row["groups"]) != 3 or sum(row["groups"]) != 16384:
        raise ValueError("Invalid source or power class sizes")
    for result in row["arms"].values():
        pairs = result["action"]
        if len(dict(pairs)) != len(pairs) or result["metrics"] != summary(labels, pairs, np.repeat(np.arange(3), row["groups"])):
            raise ValueError(f"Corrupt action or metrics at {seed}, {db}")
        if result["seconds"] <= 0 or result["native_calls"] < sum(result["rounds"]):
            raise ValueError("Invalid cost or cancellation history")


def trial(seed, energies, version):
    from physical import frame, geometry, native
    from transfer import run

    pending = []
    for db in energies:
        target = path(seed, db)
        if target.exists():
            check(json.loads(target.read_text()), seed, db, version)
        else:
            pending.append(db)
    if not pending:
        return
    start = time.perf_counter()
    model = geometry(seed)
    setup = time.perf_counter() - start
    energy, group = np.unique(np.round(model.pattern_energy, 7), return_inverse=True)
    if len(energy) != 3 or np.any(np.diff(group) < 0):
        raise ValueError("Expected three contiguous power classes")
    ids = dict(positions=digest(model.positions), amplitudes=digest(model.amplitudes), information=digest(model.code.information))
    for db in pending:
        scenario, imag, labels = frame(model, seed, db / 100)
        hashes = dict(**ids, real=digest(scenario.y), imaginary=digest(imag))
        row = dict(seed=seed, db=db, release=version, labels=labels, hashes=hashes, groups=np.bincount(group).tolist(),
                   geometry_seconds=setup, host=socket.gethostname(), machine=platform.machine(), arms={})
        for j in range(3):
            arm = ARMS[(j + seed) % 3]
            start = time.perf_counter()
            if arm == "transfer38":
                action, meta = run(scenario)
                native_meta = meta["native"]
                extra = dict(rollback_scl512=sum(len(b["patterns"]) for b in meta["rollback_batches"]),
                             continuation_scl128=meta["continuation"]["actual_scl_calls"],
                             terminal_queries=len(meta["terminal_queries"]), rate_challenge=bool(meta["rate_challenge"]["issued"]))
            else:
                action, native_meta = native(scenario, imag if arm == "complex_native" else np.zeros_like(imag))
                extra = {}
            elapsed = time.perf_counter() - start
            pairs = sorted(action.items())
            row["arms"][arm] = dict(action=pairs, metrics=summary(labels, pairs, group), seconds=elapsed,
                                    native_calls=native_meta["calls"], rounds=native_meta["rounds"], **extra)
        if digest(scenario.y) != hashes["real"] or digest(imag) != hashes["imaginary"]:
            raise ValueError("One receiver mutated the shared observations")
        check(row, seed, db, version)
        save(path(seed, db), row)
        print(f"saved {seed} {db}", flush=True)


def choose(stage, dbs, counts):
    """Choose the next predeclared energies from all completed preceding pilots."""
    chosen = {250, 270, 290} if stage == 4 else set()
    for col in counts.T:
        status, est, _, bracket = crossing(np.array(dbs) / 100, col, 250 * len(SCOUT))
        if status == "ambiguous":
            # Keep observed straddles for confirmation of a nonmonotone pilot.
            pairs = [(a, b) for a, b, x, y in zip(dbs, dbs[1:], col, col[1:]) if (x <= 150) != (y <= 150)]
            for a, b in pairs:
                chosen.update((a, b) if stage == 4 else (round((a + b) / 2),))
        elif bracket is None:
            left = status == "left_censored"
            if stage == 1:
                chosen.add(70 if left else 570)
            if stage == 4:
                chosen.update(dbs[:2] if left else dbs[-2:])
        elif stage == 4:
            center = 5 * round(est * 20)
            chosen.update((center - 15, center, center + 15, *(round(v * 100) for v in bracket)))
        elif stage in (2, 3):
            chosen.add(round(50 * sum(bracket)))
    return sorted(chosen if stage == 4 else chosen.difference(dbs))


def plan(stage, version):
    previous = []
    for step in range(stage + 1):
        if step == 0:
            new = [170, 270, 370]
        else:
            dbs = sorted(set(previous))
            counts = np.zeros((len(dbs), 3), dtype=int)
            for i, db in enumerate(dbs):
                for seed in SCOUT:
                    row = json.loads(path(seed, db).read_text())
                    check(row, seed, db, version)
                    counts[i] += [row["arms"][arm]["metrics"]["list_misses"] for arm in ARMS]
            new = choose(step, dbs, counts)
        previous.extend(new)
    return new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=range(5))
    parser.add_argument("shard", type=int, nargs="?", help="One-based geometry shard; omit to print planned grid")
    args = parser.parse_args()
    version = release()
    grid = plan(args.stage, version)
    if args.shard is None:
        print(grid)
    else:
        seeds = CONFIRM if args.stage == 4 else SCOUT
        if not 1 <= args.shard <= len(seeds):
            parser.error("shard outside stage range")
        trial(seeds[args.shard - 1], grid, version)
