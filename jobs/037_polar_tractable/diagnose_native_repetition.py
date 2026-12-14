"""Fresh paired complete-receiver validation of native repetition compression beyond rate-zero."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_native_rate_zero import run as reference
from framework.polar_native_repetition import run as candidate
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import integer
from rollback_frames import geometry, make_frame
from diagnose_full_pattern import digest, evaluate, write_json
from diagnose_native_rate_zero import (NATIVE_KEYS, SOURCES as RATE_ZERO_SOURCES, RecordedRateZero, RecordingMixin,
                                       input_snapshot, native_replay, semantic_signature)

BASE = ROOT / "results/polar_dec35_exploration_2026-11-11/repetition/receiver"
SEEDS = list(range(6901, 6917))
SOURCES = RATE_ZERO_SOURCES + ["framework/polar_repetition_scl.py", "framework/polar_native_repetition.py",
    "tests/polar_repetition_scl_test.py", "tests/polar_native_repetition_test.py",
    "jobs/037_polar_tractable/diagnose_native_repetition.py"]


class RecordedRepetition(RecordingMixin, RepetitionPolarCode):
    pass


def compare_native(scenario, arms):
    recorded, traces = {}, {}
    for name, provider in (("reference", RecordedRateZero), ("candidate", RecordedRepetition)):
        accepted, meta, trace, seconds = native_replay(scenario, provider)
        traces[name] = trace
        recorded[name] = {"accepted": sorted(accepted.items()), "meta": meta, "seconds": seconds,
                          "matches_timed_aggregate": all(meta[key] == arms[name]["meta"]["native"][key] for key in NATIVE_KEYS)}
    started = time.perf_counter()
    old, new = traces["reference"], traces["candidate"]
    same_inputs = len(old) == len(new)
    same_payloads, metrics_ok, maximum_error = same_inputs, True, 0.
    differences = []
    for index, (left, right) in enumerate(zip(old, new)):
        inputs_equal, payloads_equal = left[0] == right[0], np.array_equal(left[1], right[1])
        same_inputs = same_inputs and inputs_equal
        same_payloads = same_payloads and payloads_equal
        if inputs_equal and payloads_equal and len(left[2]):
            error = float(np.max(np.abs(left[2] - right[2])))
            maximum_error = max(maximum_error, error)
            metrics_ok = metrics_ok and error <= 5e-12 * (1 + np.max(np.abs(left[2])))
        if not inputs_equal or not payloads_equal:
            differences.append({"query": index, "same_llr_bytes": inputs_equal, "same_ordered_payloads": payloads_equal})
    for name, trace in traces.items():
        recorded[name]["queries"] = [{"query": index, "llr_sha256": hashlib.sha256(llr).hexdigest(),
            "payload_ids": [integer(payload) for payload in payloads], "metrics": metrics.tolist()}
            for index, (llr, payloads, metrics) in enumerate(trace)]
    checks = {"native_aggregates_match_timed": all(row["matches_timed_aggregate"] for row in recorded.values()),
              "same_native_accepted_map": recorded["reference"]["accepted"] == recorded["candidate"]["accepted"],
              "same_native_query_count": len(old) == len(new), "same_native_llr_bytes": same_inputs,
              "same_native_ordered_payloads": same_payloads, "metric_tolerance": bool(metrics_ok)}
    return {"arms": recorded, "checks": checks, "differences": differences, "maximum_metric_error": maximum_error,
            "comparison_seconds": time.perf_counter() - started,
            "scope": "Separate instrumented native replay, excluded from receiver timing. Exact input-byte comparison "
                     "and ordered-payload comparison; each replay must match its timed native aggregate."}


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCES}


def evidence_hashes():
    paths = [BASE.parent / name for name in ("algebra.json", "finite_full.json", "design.json", "pre_main.json")]
    paths += [BASE / name for name in ("helper_smoke.py", "helper_smoke.json")]
    paths += [BASE.parent / "development" / name for name in ("summary.json", "source_freeze.json", "audit_review.json")]
    paths += [BASE.parent / "development" / f"round_{repetition}_frame_{seed}.json"
              for repetition in range(3) for seed in (6501, 6502, 6503, 6504)]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def freeze(out):
    if out.exists():
        raise FileExistsError("Choose a fresh output directory")
    design = json.loads((BASE / "design.json").read_text())
    checked = json.loads((BASE / "pre_main.json").read_text())
    if not checked["passed"] or checked["design_sha256"] != digest(BASE / "design.json"):
        raise ValueError("Require reviewed preflight of this frozen design")
    if checked["source_sha256"] != source_hashes() or checked["evidence_sha256"] != evidence_hashes():
        raise ValueError("Source or development evidence differs from reviewed preflight")
    if (design["panel"]["seeds"] != SEEDS or design["gates"]["pooled_geometry_inclusive_receiver_ratio_at_most"] != .97
            or design["gates"]["candidate_faster_frames_at_least"] != 12):
        raise ValueError("Fresh panel or gates differ from frozen declaration")
    if not json.loads((BASE.parent / "development/summary.json").read_text())["passed"]:
        raise ValueError("Require the fixed development gate to pass")
    out.mkdir(parents=True)
    (out / "design.json").write_bytes((BASE / "design.json").read_bytes())
    for name in SOURCES:
        target = out / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    manifest = {"utc": datetime.now(timezone.utc).isoformat(), "sources": source_hashes(), "evidence": evidence_hashes(),
                "design_sha256": digest(out / "design.json"), "pre_main_sha256": digest(BASE / "pre_main.json")}
    write_json(out / "source_freeze.json", manifest)
    return manifest


def summarize(rows):
    if [(row["seed"], row["frame"]) for row in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError("Require all16 predetermined frames in seed order")
    names = ("reference", "candidate")
    costs = {name: sum(row["receiver_with_geometry_seconds"][name] for row in rows) for name in names}
    faster = [row["seed"] for row in rows if row["receiver_with_geometry_seconds"]["candidate"] <
              row["receiver_with_geometry_seconds"]["reference"]]
    totals = {name: {key: sum(row["metrics"][name][key] for row in rows) for key in
        ("matched_copies", "misses", "false_copies", "output_copies", "multiplicity_capable_oracle_bank_miss_floor")}
        for name in names}
    gates = {"all_complete": all(row["arms"][name]["meta"]["complete"] for row in rows for name in names),
             "identical_receiver_semantics": all(row["identical_receiver_semantics"] for row in rows),
             "original_inputs_unchanged": all(all(row["original_inputs_unchanged"].values()) for row in rows),
             "native_replay_and_metric_checks": all(all(row["native_audit"]["checks"].values()) for row in rows),
             "three_percent_complete_receiver_saving": costs["candidate"] <= .97 * costs["reference"],
             "candidate_faster_at_least12_frames": len(faster) >= 12}
    return {"totals": totals, "receiver_with_geometry_seconds": costs, "ratio": costs["candidate"] / costs["reference"],
            "candidate_faster_seeds": faster, "candidate_faster_frames": len(faster), "gates": gates,
            "passed": all(gates.values()),
            "native_replay_seconds": sum(row["native_audit"]["arms"][name]["seconds"] for row in rows for name in names),
            "native_trace_comparison_seconds": sum(row["native_audit"]["comparison_seconds"] for row in rows),
            "maximum_native_metric_error": max(row["native_audit"]["maximum_metric_error"] for row in rows),
            "finite_counterexamples": {"ordered_differences": 17, "first_candidate_differences": 2,
                                        "support_differences": 0, "record": str((BASE.parent / "finite_full.json").relative_to(ROOT))},
            "scope": "Fresh complete-receiver computational comparison beyond native rate-zero; no new discovery method. "
                     "Both arms use identical terminal completion. Known finite floating-order counterexamples remain."}


def main(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows = []
    for seed in SEEDS:
        tick = time.perf_counter()
        model, balance = geometry(seed)
        geometry_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter() - tick
        code, original_model = scenario.model.code, scenario.model
        tick = time.perf_counter()
        before = input_snapshot(scenario)
        verification_seconds = time.perf_counter() - tick
        arms, unchanged = {}, {}
        order = ("reference", "candidate") if seed % 2 else ("candidate", "reference")
        for name in order:
            tick = time.perf_counter()
            counts, meta = reference(scenario) if name == "reference" else candidate(scenario)
            wall = time.perf_counter() - tick
            arms[name] = {"action": sorted(counts.items()), "meta": meta, "wall_seconds": wall}
            tick = time.perf_counter()
            unchanged[name] = (scenario.model is original_model and scenario.model.code is code and input_snapshot(scenario) == before)
            verification_seconds += time.perf_counter() - tick
            print(json.dumps({"seed": seed, "stage": "timed_arm_complete", "arm": name, "seconds": wall}), flush=True)
        identical = (arms["reference"]["action"] == arms["candidate"]["action"] and
                     semantic_signature(arms["reference"]["meta"]) == semantic_signature(arms["candidate"]["meta"]))
        audit = compare_native(scenario, arms)
        metrics = {name: evaluate(Counter(dict(arm["action"])), arm["meta"]["bank"], labels, scenario.k)
                   for name, arm in arms.items()}
        row = {"seed": seed, "frame": 0, "labels": labels, "balance": balance, "order": order,
               "geometry_seconds": geometry_seconds, "source_seconds": source_seconds,
               "input_snapshot": before, "original_inputs_unchanged": unchanged, "verification_seconds": verification_seconds,
               "arms": arms, "metrics": metrics, "native_audit": audit, "identical_receiver_semantics": identical,
               "receiver_with_geometry_seconds": {name: geometry_seconds + arm["wall_seconds"] for name, arm in arms.items()}}
        write_json(out / f"frame_{seed}.json", row)
        rows.append(row)
        print(json.dumps({"seed": seed, "stage": "frame_complete", "identical": identical,
            "audit_checks": audit["checks"], "elapsed_seconds": time.perf_counter() - started}), flush=True)
    result = summarize(rows)
    if (source_hashes() != manifest["sources"] or evidence_hashes() != manifest["evidence"]
            or digest(BASE / "design.json") != manifest["design_sha256"]):
        raise AssertionError("Frozen source, evidence or design changed")
    result.update({"all_sources_and_evidence_unchanged": True, "elapsed_seconds": time.perf_counter() - started,
        "source_freeze_sha256": digest(out / "source_freeze.json"),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)})
    write_json(out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
