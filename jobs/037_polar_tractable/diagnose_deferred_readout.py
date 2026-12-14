"""Time deferred polar readout on every archived native input of four paid DEC-35 frames."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_deferred_readout import DeferredReadoutPolarCode
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import Work
from diagnose_full_pattern import digest, write_json
from diagnose_native_rate_zero import NATIVE_KEYS, input_snapshot
from rollback_frames import geometry, make_frame

STUDY = ROOT / "results/polar_dec35_exploration_2026-11-11"
BASE, PAID = STUDY/"algebra/serial_next", STUDY/"repetition/receiver/main"
SEEDS, CALLS = (6901, 6902, 6903, 6904), (493, 399, 380, 464)
PROVIDERS = {"A": RepetitionPolarCode, "B": DeferredReadoutPolarCode}
SOURCES = ("framework/polar_deferred_readout.py", "framework/polar_repetition_scl.py", "framework/polar_fast_scl.py",
           "framework/polar_tractable.py", "baselines/polar.py", "baselines/odma_polar.py", "benchmarks/polar_energy_geometry.py",
           "jobs/037_polar_tractable/rollback_frames.py", "jobs/037_polar_tractable/diagnose_native_rate_zero.py",
           "jobs/037_polar_tractable/diagnose_full_pattern.py", "jobs/037_polar_tractable/diagnose_deferred_readout.py",
           "tests/polar_deferred_readout_test.py", "tests/polar_deferred_readout_driver_test.py", "pyproject.toml", "uv.lock")


def hashes():
    evidence = [BASE/s for s in ("kernel_design.json", "finite_design.json", "finite.py", "finite.json", "provider_finite.log")]
    evidence += [PAID/s for s in ("source_freeze.json", "summary.json", "design.json")]
    evidence += [PAID/f"frame_{seed}.json" for seed in SEEDS]
    return {"sources": {s: digest(ROOT/s) for s in SOURCES},
            "evidence": {str(path.relative_to(ROOT)): digest(path) for path in evidence}}


def capture(scenario, archive):
    model, residual = scenario.model, scenario.y.copy()
    native = archive["native_audit"]["arms"]["candidate"]
    timed = archive["arms"]["candidate"]["meta"]["native"]
    if not all(archive["native_audit"]["checks"].values()) or not native["matches_timed_aggregate"]:
        raise ValueError("Require a verified archived native replay")
    if any(native["meta"][key] != timed[key] for key in NATIVE_KEYS):
        raise ValueError("Archive native replay differs from timed native run")
    if input_snapshot(scenario) != archive["input_snapshot"]:
        raise ValueError("Physical scenario differs from archived inputs")
    accepted, bank, rounds, contexts = {}, set(), [], []
    work = Work(model)
    for step in range(30):
        h = scenario.k - len(accepted)
        if h == 0:
            break
        variance = scenario.noise_var + (h-1)/model.n
        current = []
        for p in work.patterns(residual, h+5):
            p = int(p)
            llr = 2 * model.amplitudes[p] * residual[model.positions[p]] / variance
            parsed = native["queries"][len(contexts)]
            if parsed["query"] != len(contexts) or hashlib.sha256(llr.tobytes()).hexdigest() != parsed["llr_sha256"]:
                raise ValueError("Reconstructed chronological LLR differs from paid native query")
            full_ids = [(p << model.b) | word for word in parsed["payload_ids"]]
            if len(full_ids) != len(parsed["metrics"]) or any(model.split(w)[0] != p for w in full_ids):
                raise ValueError("Invalid archived pattern association or metrics")
            llr.setflags(write=False)
            contexts.append((p, llr, full_ids, np.array(parsed["metrics"], dtype=np.float64)))
            bank.update(full_ids)
            if full_ids and full_ids[0] not in accepted:
                accepted[full_ids[0]] = step
                current.append(full_ids[0])
                if len(accepted) == scenario.k:
                    break
        rounds.append(len(current))
        if not current:
            break
        for word in current:
            p, values = model.symbols(word)
            residual[model.positions[p]] -= values
    meta = {"calls": len(contexts), "rounds": rounds, "valid_ids": sorted(bank),
            "residual_sha256": hashlib.sha256(residual.tobytes()).hexdigest()}
    if (len(contexts) != len(native["queries"]) or sorted(accepted.items()) != list(map(tuple, native["accepted"]))
            or any(meta[key] != native["meta"][key] for key in NATIVE_KEYS)):
        raise ValueError("Reconstructed native bank, accepted map or stopping point differs")
    return contexts


def run_queries(model, contexts, provider):
    started = time.perf_counter()
    code = provider(model.b, model.code.n, model.code.crc_bits, model.code.list_size)
    setup = time.perf_counter()-started
    outputs = []
    for pattern, llr, _, _ in contexts:
        payloads, metrics = code.decode_list(llr)
        full_ids = [model.word(pattern, bits) for bits in payloads]
        outputs.append((full_ids, payloads, metrics))
    elapsed = time.perf_counter()-started
    verify = time.perf_counter()
    differences, rows = 0, []
    for index, ((pattern, llr, expected, archived_metrics), (words, payloads, metrics)) in enumerate(zip(contexts, outputs, strict=True)):
        same = (words == expected and metrics.shape == archived_metrics.shape and metrics.dtype == archived_metrics.dtype
                and metrics.tobytes() == archived_metrics.tobytes() and payloads.shape == (len(expected), model.b)
                and payloads.dtype == np.uint8 and np.all((payloads == 0) | (payloads == 1)))
        differences += int(not same)
        rows.append(dict(query=index, pattern=pattern, llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),
                         full_ids=words, metrics=metrics.tolist(), archive_equal=bool(same)))
    return dict(seconds=elapsed, setup_seconds=setup, verification_seconds=time.perf_counter()-verify, differences=differences, rows=rows)


def summary(rows):
    if [item["seed"] for item in rows] != list(SEEDS):
        raise ValueError("Require the complete four-frame panel in order")
    costs, by_seed, differences = dict.fromkeys(PROVIDERS, 0.), [], 0
    for index, (item, calls) in enumerate(zip(rows, CALLS, strict=True)):
        if item["calls"] != calls or len(item["rounds"]) != 2:
            raise ValueError("Missing archived inputs or timing rounds")
        totals = dict.fromkeys(PROVIDERS, 0.)
        for turn, block in enumerate(item["rounds"]):
            if block["order"] != (["A", "B"] if (index+turn)%2 == 0 else ["B", "A"]) or list(block["arms"]) != block["order"]:
                raise ValueError("Provider order differs from design")
            for name, work in block["arms"].items():
                if len(work["rows"]) != calls or not 0 < work["setup_seconds"] < work["seconds"]:
                    raise ValueError("Missing provider calls or invalid charged elapsed time")
                if [r["query"] for r in work["rows"]] != list(range(calls)):
                    raise ValueError("Provider queries differ from archived chronology")
                errors = sum(not r["archive_equal"] for r in work["rows"])
                if errors != work["differences"]:
                    raise ValueError("Per-query checks differ from reported totals")
                differences += errors
                totals[name] += work["seconds"]
        if min(totals.values()) <= 0:
            raise ValueError("Missing a timing arm")
        for name in PROVIDERS:
            costs[name] += totals[name]
        by_seed.append(totals)
    ratio = costs["B"]/costs["A"]
    faster = sum(row["B"] < row["A"] for row in by_seed)
    gates = dict(no_differences=differences == 0, pooled_ratio_at_most_95_percent=ratio <= .95,
                 faster_at_least_three_frames=faster >= 3)
    return dict(passed=all(gates.values()), gates=gates, distinct_archived_calls=sum(CALLS), timed_calls_per_arm=2*sum(CALLS),
                costs_seconds=costs, by_seed_seconds=by_seed, B_over_A=ratio, faster_frames=faster, differences=differences,
                capture_and_geometry_seconds=sum(item["capture_and_geometry_seconds"] for item in rows),
                warmup_seconds=sum(work["seconds"] for item in rows for work in item["warmup"].values()),
                verification_seconds=sum(work["verification_seconds"] for item in rows for block in item["rounds"]
                                         for work in block["arms"].values()))


def main(out):
    started = time.perf_counter()
    manifest = hashes()
    preflight = json.loads((BASE/"preflight.json").read_text())
    if not preflight["passed"] or manifest != preflight["hashes"]:
        raise ValueError("Require passing preflight on the frozen provider, tests, driver and all inputs")
    out.mkdir(parents=True, exist_ok=False)
    for name in SOURCES:
        path = out/"source"/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
    (out/"design.json").write_bytes((BASE/"kernel_design.json").read_bytes())
    write_json(out/"source_freeze.json", dict(**manifest, preflight_sha256=digest(BASE/"preflight.json"),
                                              python=sys.version, numpy=np.__version__, platform=platform.platform()))
    rows = []
    for index, (seed, calls) in enumerate(zip(SEEDS, CALLS, strict=True)):
        tick = time.perf_counter()
        archive = json.loads((PAID/f"frame_{seed}.json").read_text())
        model, balance = geometry(seed)
        scenario, labels = make_frame(model, seed, 0)
        if archive["seed"] != seed or archive["frame"] != 0 or archive["labels"] != labels or archive["balance"] != balance:
            raise ValueError("Paid labels, balance or seed differ from reconstructed physical frame")
        contexts = capture(scenario, archive)
        if len(contexts) != calls:
            raise ValueError("Native query count differs from frozen panel")
        row = dict(seed=seed, calls=calls, capture_and_geometry_seconds=time.perf_counter()-tick, rounds=[])
        row["warmup"] = {name: run_queries(model, contexts[:4], provider) for name, provider in PROVIDERS.items()}
        for turn in range(2):
            order = ["A", "B"] if (index+turn)%2 == 0 else ["B", "A"]
            block = dict(order=order, arms={})
            for name in order:
                block["arms"][name] = run_queries(model, contexts, PROVIDERS[name])
                print(json.dumps(dict(seed=seed, turn=turn, arm=name, seconds=block["arms"][name]["seconds"])), flush=True)
            row["rounds"].append(block)
        if input_snapshot(scenario) != archive["input_snapshot"]:
            raise ValueError("Physical scenario changed during query replay")
        write_json(out/f"frame_{seed}.json", row)
        rows.append(row)
    result = summary(rows)
    if manifest != hashes():
        raise ValueError("Source or archival evidence changed")
    warmup_errors = sum(work["differences"] for row in rows for work in row["warmup"].values())
    result["gates"]["all_warmups_agree"] = warmup_errors == 0
    result.update(passed=all(result["gates"].values()), all_source_and_capture_checks=True, elapsed_seconds=time.perf_counter()-started,
                  peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, peak_rss_units="bytes" if sys.platform=="darwin" else "KiB",
                  scope="Archived native query cost including cold setup and complete candidate association. No new receiver performance panel.")
    write_json(out/"summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
