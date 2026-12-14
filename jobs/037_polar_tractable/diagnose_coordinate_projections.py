"""Frozen supplied-pattern mechanism gate for CRC/polar coordinate projections; not a receiver."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_projected_code import ProjectedCode
from framework.polar_tractable import bits
from rollback_frames import geometry, make_frame


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def main(out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    declaration = ROOT / "results/polar_projection_2026-11-11"
    for name in ("design.json", "pre_execution_amendment.json"):
        if out.resolve() != declaration.resolve():
            shutil.copyfile(declaration / name, out / name)
    if (out / "rows.jsonl").exists() or (out / "source_freeze.json").exists():
        raise FileExistsError("Use a fresh output directory; never overwrite frozen evidence")
    sources = ["baselines/polar.py", "baselines/odma_polar.py", "benchmarks/polar_energy_geometry.py",
               "framework/polar_tractable.py", "framework/polar_projected_code.py",
               "jobs/037_polar_tractable/rollback_frames.py", "jobs/037_polar_tractable/diagnose_coordinate_projections.py",
               "tests/polar_projected_code_test.py"]
    frozen = out / "source"
    for relative in sources:
        target = frozen / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    manifest = {p: digest(ROOT / p) for p in sources}
    manifest.update({name: digest(out / name) for name in ("design.json", "pre_execution_amendment.json")})
    (out / "source_freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    start = time.perf_counter()
    code = PolarCode(87, 512, 16, 128)
    projected = ProjectedCode(code, beam_size=64, max_expansion=1 << 20, max_leaf_rank=17)
    projection_setup = time.perf_counter() - start
    (out / "projection_setup.json").write_text(json.dumps(clean(projected.metadata), indent=2) + "\n")
    wide = PolarCode(87, 512, 16, 512)
    rows, frames = [], []
    with (out / "rows.jsonl").open("x") as handle:
        for seed in (5401, 5402, 5403, 5404):
            start = time.perf_counter()
            model, balance = geometry(seed)
            geometry_seconds = time.perf_counter() - start
            start = time.perf_counter()
            scenario, labels = make_frame(model, seed, 0)
            noise = scenario.y.copy()
            for word in labels:
                p, values = model.symbols(word)
                noise[model.positions[p]] -= values
            source_seconds = time.perf_counter() - start
            frames.append(dict(seed=seed, frame=0, truth=labels, balance=balance, geometry_seconds=geometry_seconds,
                               source_seconds=source_seconds, y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
                               repeated_pattern_copies=sum(c for c in Counter(w >> 87 for w in labels).values() if c > 1),
                               repeated_message_copies=sum(c for c in Counter(labels).values() if c > 1)))
            for slot, word in enumerate(labels[:16]):
                pattern, payload_integer = model.split(word)
                truth = bits(payload_integer, 87)
                for mode in ("mixed", "isolated"):
                    start = time.perf_counter()
                    if mode == "mixed":
                        observation = scenario.y[model.positions[pattern]]
                        variance = scenario.noise_var + 99 / model.n
                    else:
                        _, signal = model.symbols(word)
                        observation = signal + noise[model.positions[pattern]]
                        variance = scenario.noise_var
                    llr = 2 * model.amplitudes[pattern] * observation / variance
                    llr_seconds = time.perf_counter() - start
                    record = dict(seed=seed, frame=0, slot=slot, mode=mode, pattern=pattern, target=word,
                                  variance=variance, llr_seconds=llr_seconds,
                                  llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest())
                    arms = ["projected", "scl128", "scl512"]
                    offset = (slot + seed + (mode == "isolated")) % 3
                    arms = arms[offset:] + arms[:offset]
                    returned = None
                    for arm in arms:
                        start = time.perf_counter()
                        if arm == "projected":
                            payloads, meta = projected.query(llr)
                            returned = payloads.copy()
                        else:
                            payloads, _ = (code if arm == "scl128" else wide).decode_list(llr)
                            meta = {}
                        seconds = time.perf_counter() - start
                        ids = [model.word(pattern, v) for v in payloads]
                        record[arm] = dict(ids=ids, hit=word in ids, first_hit=bool(ids and ids[0] == word),
                                           seconds=seconds, meta=meta)
                    start = time.perf_counter()
                    observed, diagnostics = projected.query(llr, truth=truth)
                    observer_seconds = time.perf_counter() - start
                    if not np.array_equal(returned, observed):
                        raise AssertionError("Truth observer changed discovery")
                    record.update(observer_seconds=observer_seconds, diagnostics=diagnostics)
                    record = clean(record)
                    rows.append(record)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
            print(json.dumps({"seed": seed, "completed_queries": len(rows), "elapsed_seconds": time.perf_counter()-started}), flush=True)
    totals = {}
    for mode in ("mixed", "isolated"):
        selected = [r for r in rows if r["mode"] == mode]
        totals[mode] = {arm: {"hits": sum(r[arm]["hit"] for r in selected),
                              "first_hits": sum(r[arm]["first_hit"] for r in selected),
                              "seconds": sum(r[arm]["seconds"] for r in selected)}
                        for arm in ("projected", "scl128", "scl512")}
        totals[mode]["exclusive_to_projected_vs512"] = sum(r["projected"]["hit"] and not r["scl512"]["hit"] for r in selected)
        totals[mode]["lost_to512"] = sum(r["scl512"]["hit"] and not r["projected"]["hit"] for r in selected)
    projected_seconds = sum(r["projected"]["seconds"] for r in rows)
    baseline_seconds = sum(r["scl512"]["seconds"] for r in rows)
    gate = dict(mixed_hits=totals["mixed"]["projected"]["hits"] >= totals["mixed"]["scl512"]["hits"],
                mixed_exclusive=totals["mixed"]["exclusive_to_projected_vs512"] >= 2,
                isolated_hits=totals["isolated"]["projected"]["hits"] >= .8 * totals["isolated"]["scl128"]["hits"],
                query_cost=projected_seconds <= 4 * baseline_seconds)
    summary = dict(totals=totals, gate=gate, passed=all(gate.values()), projection_setup_seconds=projection_setup,
                   geometry_seconds=sum(f["geometry_seconds"] for f in frames),
                   frame_source_seconds=sum(f["source_seconds"] for f in frames),
                   observer_seconds=sum(r["observer_seconds"] for r in rows),
                   query_seconds_ratio=projected_seconds / baseline_seconds,
                   elapsed_seconds=time.perf_counter() - started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   frames=frames, source_freeze_sha256=digest(out / "source_freeze.json"),
                   scope="Supplied-pattern complete-message discovery, no unknown-pattern receiver or count-PUPE result")
    (out / "summary.json").write_text(json.dumps(clean(summary), indent=2) + "\n")
    print(json.dumps({"totals": totals, "gate": gate, "passed": summary["passed"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
