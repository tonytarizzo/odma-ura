"""Frozen one-pass unknown-pattern evidence gate; complete SIC and count readout remain a later stage."""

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
from baselines.polar import PolarCode
from framework.polar_pattern_evidence import PatternEvidence
from rollback_frames import geometry, make_frame

SEEDS = (5601, 5602, 5603, 5604)
ARMS = ("code", "independent", "absolute")
DECLARATION = ROOT / "results/polar_continued_largeB_2026-11-11/design.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    with Path(path).open("x") as handle:
        handle.write(json.dumps(value, indent=2) + "\n")


def independent_scores(model, residual, variance, nuisance_mean, batch_size=128):
    """Standalone O(P*Nc) fixed-c0 evidence; no Walsh work is charged to this control."""
    started = time.perf_counter()
    centered = np.asarray(residual) - nuisance_mean
    result = np.empty(model.p)
    for start in range(0, model.p, batch_size):
        stop = min(model.p, start + batch_size)
        amplitudes = model.amplitudes[start:stop]
        fields = amplitudes * centered[model.positions[start:stop]] / variance
        energy = np.square(amplitudes).sum(axis=1) / (2 * variance)
        result[start:stop] = fields[:, 0] + (np.logaddexp(fields[:, 1:], -fields[:, 1:]) - np.log(2.)).sum(1) - energy
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite independent-source evidence")
    return result, {"seconds": time.perf_counter() - started, "patterns_scored": model.p,
                    "physical_entries_gathered": model.p * model.code.n, "fwht_additions": 0,
                    "scope": "Standalone exact independent signs with fixed c0=0 under the same Gaussian surrogate"}


def top_patterns(scores, count):
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all() or not 0 <= count <= len(scores):
        raise ValueError("Require finite complete pattern scores and a valid query count")
    return np.argsort(-scores, kind="stable")[:count]


def first_action(query_ids, k):
    action, bank = Counter(), set()
    for ids in query_ids:
        bank.update(ids)
        if ids and ids[0] not in action and sum(action.values()) < k:
            action[ids[0]] = 1
    return action, bank


def decode_patterns(scenario, selected, code):
    """No source labels, target patterns or oracle acceptance enter this operation."""
    started = time.perf_counter()
    variance = scenario.noise_var + (scenario.k - 1) / scenario.model.n
    queries, llr_seconds, decode_seconds, id_seconds = [], 0., 0., 0.
    for rank, pattern in enumerate(selected):
        pattern = int(pattern)
        t0 = time.perf_counter()
        llr = 2 * scenario.model.amplitudes[pattern] * scenario.y[scenario.model.positions[pattern]] / variance
        llr_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        payloads, metrics = code.decode_list(llr)
        decode_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        ids = [scenario.model.word(pattern, payload) for payload in payloads]
        id_seconds += time.perf_counter() - t0
        queries.append({"rank": rank, "pattern": pattern, "ids": ids, "path_metrics": metrics.tolist(),
                        "llr_sha256": hashlib.sha256(llr.tobytes()).hexdigest()})
    t0 = time.perf_counter()
    action, bank = first_action([q["ids"] for q in queries], scenario.k)
    readout_seconds = time.perf_counter() - t0
    return {"queries": queries, "action": sorted(action.items()), "bank": sorted(bank), "query_count": len(selected),
            "variance": variance, "llr_seconds": llr_seconds, "decode_seconds": decode_seconds, "id_seconds": id_seconds,
            "readout_seconds": readout_seconds, "query_wall_seconds": time.perf_counter() - started,
            "action_scope": "First CRC-valid ID per selected pattern, distinct-ID action capped atK; all105 queries still executed"}


def evaluate(result, labels, k):
    started = time.perf_counter()
    truth, action, bank = Counter(labels), Counter(dict(result["action"])), set(result["bank"])
    matched = sum((truth & action).values())
    covered_copies = sum(count for word, count in truth.items() if word in bank)
    true_ids = sorted(bank.intersection(truth))
    return {"matched_copies": matched, "misses": k - matched, "count_pupe": (k - matched) / k,
            "false_output_copies": sum(action.values()) - matched, "output_copies": sum(action.values()),
            "bank_true_unique_ids": true_ids, "bank_false_unique_ids": sorted(bank.difference(truth)),
            "bank_size": len(bank), "bank_covered_true_copies": covered_copies,
            "multiplicity_capable_oracle_bank_miss_floor": k - covered_copies,
            "evaluation_seconds": time.perf_counter() - started}


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    owned = ["design.json", "gate_interpretation.json", "source_freeze.json", "summary.json", "completion.json"]
    owned += [f"frame_{seed}.json" for seed in SEEDS] + [f"scores_{seed}.npz" for seed in SEEDS]
    if any((out / name).exists() for name in owned):
        raise FileExistsError("Use an output directory without prior frozen evidence; existing records will not be overwritten")
    design = json.loads(DECLARATION.read_text())
    settings = design["pattern_evidence"]["settings"]
    if settings["batch_size"] != 128 or settings["pattern_queries"] != 105 or design["query_panel"]["seeds"] != list(SEEDS):
        raise ValueError("Frozen design differs from this fixed driver")
    with (out / "design.json").open("xb") as handle:
        handle.write(DECLARATION.read_bytes())
    interpretation = {
        "declared_before_channel_execution": True,
        "truehits": "Correctly matched copies in the capped first-valid distinct-ID output actions, summed across4 frames.",
        "new_ids": "Sum acrossframes of distinct true IDs in codebank absent from BOTH complete controlbanks; repeats within a frame do not inflate this count.",
        "action": "Perform all105 calls; first valid ID of each query is accepted once in ranking order untilK=100. Bank retains every valid ID even after output cap.",
        "bank_floor": "Oracle allows all true multiplicities for each ID present in the bank; not an implemented count readout.",
        "pass": "new_ids>=4; code matched copies strictly greater than eachcontrol; code falsecopies<=eachcontrol+2.",
        "cost": "No matched-runtime gate. Code pays complete FWHT scorer; independent pays separately measured O(P512) scorer. All arms pay their own105 SCL128 calls.",
        "scope": "Observation-only firstpass; no SIC, supplied patterns or complete count-receiver claim. Same fresh frames as other providers are shared evidence, not new independent replications."}
    json_write(out / "gate_interpretation.json", interpretation)
    sources = ["baselines/polar.py", "baselines/odma_polar.py", "benchmarks/polar_energy_geometry.py",
               "framework/polar_tractable.py", "framework/polar_pattern_evidence.py",
               "jobs/037_polar_tractable/rollback_frames.py", "jobs/037_polar_tractable/diagnose_pattern_evidence.py",
               "tests/polar_pattern_evidence_test.py"]
    for relative in sources:
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write((ROOT / relative).read_bytes())
    manifest = {"utc": datetime.now(timezone.utc).isoformat(), "sources": {p: digest(ROOT / p) for p in sources},
                "design_sha256": digest(out / "design.json"), "interpretation_sha256": digest(out / "gate_interpretation.json")}
    json_write(out / "source_freeze.json", manifest)
    return manifest


def main(out):
    started = time.perf_counter()
    t0 = time.perf_counter()
    manifest = freeze(out)
    freeze_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    code = PolarCode(87, 512, 16, list_size=128)
    code_setup_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    scorer = PatternEvidence(code, batch_size=128)
    evidence_setup_seconds = time.perf_counter() - t0
    records, serialization = [], []
    for index, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        model, balance = geometry(seed)
        geometry_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        frame_seconds = time.perf_counter() - t0
        variance, nuisance_mean = scenario.noise_var + 99 / model.n, 99 * model.mean
        order = list(ARMS[index % 3:] + ARMS[:index % 3])
        scores, arms, independent_from_code = {}, {}, None
        for arm in order:
            if arm == "code":
                scores[arm], independent_from_code, score_meta = scorer.scores(model, scenario.y, variance, nuisance_mean)
            elif arm == "independent":
                scores[arm], score_meta = independent_scores(model, scenario.y, variance, nuisance_mean)
            else:
                t0 = time.perf_counter()
                scores[arm] = np.abs(scenario.y[model.positions]).sum(axis=1)
                score_meta = {"seconds": time.perf_counter() - t0, "patterns_scored": model.p,
                              "physical_entries_gathered": model.p * 512, "fwht_additions": 0}
            t0 = time.perf_counter()
            selected = top_patterns(scores[arm], 105)
            selection_seconds = time.perf_counter() - t0
            decoded = decode_patterns(scenario, selected, code)
            arms[arm] = {**decoded, "score_meta": score_meta, "selected_patterns": selected.tolist(),
                         "selected_scores": scores[arm][selected].tolist(), "selection_seconds": selection_seconds,
                         "receiver_work_seconds": score_meta["seconds"] + selection_seconds + decoded["query_wall_seconds"]}
        independent_difference = float(np.max(abs(independent_from_code - scores["independent"])))
        if independent_difference > 1e-12:
            raise AssertionError("Standalone independent score differs from the matched code-scorer control")
        for arm in ARMS:
            arms[arm]["evaluation"] = evaluate(arms[arm], labels, scenario.k)
        true_ids = set(labels)
        new_ids = sorted(true_ids.intersection(arms["code"]["bank"]).difference(arms["independent"]["bank"], arms["absolute"]["bank"]))
        record = {"seed": seed, "frame": 0, "truth": labels, "truth_counts": sorted(Counter(labels).items()),
                  "source_repeated_message_copies": sum(count for count in Counter(labels).values() if count > 1),
                  "source_repeated_pattern_copies": sum(count for count in Counter(word >> 87 for word in labels).values() if count > 1),
                  "y_sha256": hashlib.sha256(scenario.y.tobytes()).hexdigest(),
                  "positions_sha256": hashlib.sha256(model.positions.tobytes()).hexdigest(),
                  "amplitudes_sha256": hashlib.sha256(model.amplitudes.tobytes()).hexdigest(),
                  "balance": balance, "geometry_seconds": geometry_seconds, "frame_source_seconds": frame_seconds,
                  "variance": variance, "nuisance_mean_sha256": hashlib.sha256(nuisance_mean.tobytes()).hexdigest(),
                  "arm_order": order, "independent_score_max_difference": independent_difference,
                  "arms": arms, "new_true_unique_ids_absent_both_controls": new_ids}
        t0 = time.perf_counter()
        with (out / f"scores_{seed}.npz").open("xb") as handle:
            np.savez_compressed(handle, code=scores["code"], independent=scores["independent"], absolute=scores["absolute"])
        record["scores_sha256"] = digest(out / f"scores_{seed}.npz")
        json_write(out / f"frame_{seed}.json", record)
        serialization.append({"seed": seed, "seconds": time.perf_counter() - t0})
        records.append(record)
        print(json.dumps({"seed": seed, "matched_copies": {a: arms[a]["evaluation"]["matched_copies"] for a in ARMS},
                          "new_ids_absent_both": len(new_ids), "elapsed_seconds": time.perf_counter() - started}), flush=True)
    totals = {}
    for arm in ARMS:
        totals[arm] = {name: sum(r["arms"][arm]["evaluation"][name] for r in records)
                       for name in ("matched_copies", "misses", "false_output_copies", "output_copies",
                                    "bank_covered_true_copies", "multiplicity_capable_oracle_bank_miss_floor")}
        totals[arm].update({name: sum(r["arms"][arm][name] for r in records)
                           for name in ("receiver_work_seconds", "selection_seconds", "query_wall_seconds", "llr_seconds",
                                        "decode_seconds", "id_seconds", "readout_seconds", "query_count")})
        totals[arm]["scoring_seconds"] = sum(r["arms"][arm]["score_meta"]["seconds"] for r in records)
        totals[arm]["true_bank_unique_ids_sum_across_frames"] = sum(len(r["arms"][arm]["evaluation"]["bank_true_unique_ids"]) for r in records)
        totals[arm]["standalone_seconds_including_geometry_and_setup"] = (
            totals[arm]["receiver_work_seconds"] + sum(r["geometry_seconds"] for r in records) + code_setup_seconds
            + (evidence_setup_seconds if arm == "code" else 0.))
    novelty = sum(len(r["new_true_unique_ids_absent_both_controls"]) for r in records)
    gate = {"new_true_ids_at_least_four": novelty >= 4,
            "matched_copies_greater_each_control": all(totals["code"]["matched_copies"] > totals[a]["matched_copies"] for a in ARMS[1:]),
            "false_copies_at_most_two_extra_each": all(totals["code"]["false_output_copies"] <= totals[a]["false_output_copies"] + 2 for a in ARMS[1:])}
    unchanged = {path: digest(ROOT / path) == sha for path, sha in manifest["sources"].items()}
    if not all(unchanged.values()):
        raise AssertionError("A frozen implementation changed during the experiment")
    summary = {"totals": totals, "novel_true_ids_sum_across_frames": novelty, "gate": gate, "passed": all(gate.values()),
               "source_freeze_seconds": freeze_seconds, "code_setup_seconds": code_setup_seconds,
               "evidence_setup_seconds": evidence_setup_seconds, "evidence_metadata": scorer.metadata,
               "geometry_seconds": sum(r["geometry_seconds"] for r in records),
               "frame_source_seconds": sum(r["frame_source_seconds"] for r in records),
               "metric_evaluation_seconds": sum(r["arms"][a]["evaluation"]["evaluation_seconds"] for r in records for a in ARMS),
               "artifact_serialization_by_frame": serialization,
               "artifact_serialization_seconds": sum(s["seconds"] for s in serialization),
               "elapsed_seconds_before_summary_serialization": time.perf_counter() - started,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
               "source_hashes_unchanged": unchanged, "source_freeze_sha256": digest(out / "source_freeze.json"),
               "scope": "Firstpass unknown-pattern discovery/action under original source; count-PUPE evaluates this bounded action only. No complete SIC/count receiver or population gain claim."}
    t0 = time.perf_counter()
    json_write(out / "summary.json", summary)
    summary_seconds = time.perf_counter() - t0
    json_write(out / "completion.json", {"complete": True, "seeds": list(SEEDS), "frames": len(records),
                                        "queries": sum(totals[a]["query_count"] for a in ARMS),
                                        "summary_sha256": digest(out / "summary.json"), "summary_serialization_seconds": summary_seconds,
                                        "elapsed_seconds_before_completion_serialization": time.perf_counter() - started})
    print(json.dumps({"gate": gate, "passed": summary["passed"], "new_ids_absent_both": novelty}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
