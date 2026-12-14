"""Audit paired terminal SIC rescues. Truth is passed only to evaluation and explicit oracle controls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rollback_frames import geometry, make_frame
from rollback_rescue import count_action, discoveries, polar_list, prepare


def score_arm(s, prep, row, fresh, truth, calls, seconds, screens):
    start = time.perf_counter()
    action, readout = count_action(s, prep, row["valid_ids"], fresh)
    readout_time = time.perf_counter()-start
    native_pool = set(row["valid_ids"])
    native_counts = Counter(row["accepted"])
    matched = (action & truth).total()
    assert all(v > 0 for v in action.values()) and action.total() <= s.k
    return dict(misses=s.k-matched, false_copies=action.total()-matched, output_size=action.total(),
                new_true_copies=sum(n for w, n in truth.items() if w in fresh-native_pool),
                new_false_ids=len(fresh-native_pool-truth.keys()), coverage=sum(n for w, n in truth.items() if w in fresh|native_pool),
                action_changes=(native_counts-action).total()+(action-native_counts).total(), output=sorted(action.items()),
                calls=calls, pattern_scans=screens, discovery_seconds=seconds, readout_seconds=readout_time,
                extra_seconds=prep[-1]+seconds+readout_time, **readout)


def oracle(s, prep, truth):
    residual, atoms, products, weak, _ = prep
    accepted = Counter(atoms.keys())
    missing = truth - accepted
    false = accepted - truth
    phantom = np.zeros_like(residual)
    for w, n in false.items():
        idx, values = atoms[w]
        phantom[idx] += n * values
    noise = residual + phantom
    for w, n in missing.items():
        p, values = s.model.symbols(w)
        noise[s.model.positions[p]] -= n * values
    result = []
    for w, n in missing.items():
        p, values = s.model.symbols(w)
        idx = s.model.positions[p]
        hits = {}
        for name, samples in (("terminal", residual[idx]), ("undo_false", residual[idx] + phantom[idx]),
                              ("remove_other_missing", noise[idx] + values - phantom[idx]), ("isolated", noise[idx] + values)):
            llr = 2 * s.model.amplitudes[p] * samples / s.noise_var
            payloads, _ = s.model.code.decode_list(llr)
            hits[name] = any(s.model.word(p, v) == w for v in payloads)
        result.append(dict(word=w, copies=n, **hits))
    ordered = sorted(products, key=lambda w: (products[w], w))
    return dict(missing=result, false_ranks=[ordered.index(w)+1 for w in false], false_released=sum(false[w] for w in weak))


def audit_frame(s, labels, row):
    assert hashlib.sha256(s.y.tobytes()).hexdigest() == row["y_sha256"] and labels == row["truth"]
    prep = prepare(s, row["accepted"])
    assert hashlib.sha256(prep[0].tobytes()).hexdigest() == row["residual_sha256"]
    truth, native = Counter(labels), Counter(row["accepted"])
    # Rotate the fixed controls. The clock-based comparator uses the rollback timer from this frame.
    order = ("rollback", "flat") if row["frame"] % 2 == 0 else ("flat", "rollback")
    result = {"seed": row["seed"], "frame": row["frame"], "y_sha256": row["y_sha256"],
              "native_misses": s.k-(truth & native).total(), "native_false": (native-truth).total(),
              "native_copies": native.total(), "native_seconds": row["seconds"], "native_calls": row["calls"],
              "native_coverage": sum(n for w, n in truth.items() if w in set(row["valid_ids"])),
              "weak": prep[3], "arms": {}}
    arms = result["arms"]
    traces = {}
    for arm in order:
        ids, trace, seconds = discoveries(s, prep, arm)
        traces[arm] = trace
        arms[arm] = score_arm(s, prep, row, ids, truth, len(trace), seconds, 4 if arm == "rollback" else 1)
    budget = arms["rollback"]["discovery_seconds"]
    _, wide, _ = discoveries(s, prep, "wide", wall_budget=budget)
    shorter = sum(q["seconds"] <= budget for q in wide)
    for name, count in (("wide16", 16), ("wide_clock_lo", shorter), ("wide_clock_hi", min(shorter+1, len(wide)))):
        prefix = wide[:count]
        ids = {w for q in prefix for w in q["ids"]}
        arms[name] = score_arm(s, prep, row, ids, truth, count, prefix[-1]["seconds"] if count else 0., 1)
    arms["old_pool"] = score_arm(s, prep, row, set(), truth, 0, 0., 0)
    # Hold the chosen patterns and their branch variance fixed. This control isolates changing the residual.
    flat_cache = {(q["p"], 0): q["ids"] for q in traces["flat"]}
    counterfactual, branch_only, same_queries = set(), set(), 0
    for q in traces["rollback"]:
        key = q["p"], len(q["released"])
        if key not in flat_cache:
            var = s.noise_var + max(0, s.k - len(native) + key[1] - 1) / s.model.n
            flat_cache[key] = polar_list(s.model, s.model.code, key[0], prep[0], var)
            same_queries += 1
        counterfactual.update(flat_cache[key])
        branch_only.update(set(q["ids"])-set(flat_cache[key]))
    rollback_ids = {w for q in traces["rollback"] for w in q["ids"]}
    result["causal_control"] = dict(extra_diagnostic_calls=same_queries,
        union_exclusive_correct=sorted((rollback_ids & truth.keys()) - set(row["valid_ids"]) - counterfactual),
        union_exclusive_lost=sorted((counterfactual & truth.keys()) - set(row["valid_ids"]) - rollback_ids),
        rollback_only_correct=sorted((branch_only & truth.keys()) - set(row["valid_ids"])),
        true_coverage_same_patterns=sum(n for w, n in truth.items() if w in counterfactual|set(row["valid_ids"])))
    result["oracle"] = oracle(s, prep, truth)
    return result


def main(out, seed, frames):
    model, _ = geometry(seed)
    records = [json.loads(line) for line in (out / f"native_{seed}.jsonl").read_text().splitlines()]
    if [r["frame"] for r in records] != list(range(frames)):
        raise ValueError("Require a complete native panel in frame order")
    with (out / f"rescues_{seed}.jsonl").open("x") as handle:
        for row in records:
            s, labels = make_frame(model, seed, row["frame"])
            result = audit_frame(s, labels, row)
            handle.write(json.dumps(result) + "\n")
            handle.flush()
    print(seed, frames, "rescue frames complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    main(args.out, args.seed, args.frames)
