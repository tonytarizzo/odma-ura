"""Bounded raw continuation with the unchanged anchored legacy readout and its original candidate provenance."""

from collections import Counter
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, cavity_query


JOB_PATH = str(Path(__file__).resolve().parents[1] / "jobs/037_polar_tractable")
if JOB_PATH not in sys.path:
    sys.path.insert(0, JOB_PATH)
from rollback_rescue import count_action, prepare


def continue_legacy(scenario, initial, ids, native_accepted, native_valid_ids, progressive_found, progress=None):
    started = time.perf_counter()
    model, action = scenario.model, Counter(initial)
    if not isinstance(model.code, PolarCode):
        raise ValueError("This continuation is for the original polar encoder")
    if any(not isinstance(count, (int, np.integer)) or count < 0 for count in action.values()) or action.total() > scenario.k:
        raise ValueError("Initial counts must be nonnegative integers with total at most K")
    native_words = list(native_accepted)
    if len(native_words) != len(set(native_words)):
        raise ValueError("Native accepted IDs must be unique, as in the frozen native receiver")
    native_ids, fresh = set(native_valid_ids), set(progressive_found)
    seen = native_ids | fresh | set(initial) | set(ids)
    if any(not isinstance(word, (int, np.integer)) for word in seen | set(native_words)):
        raise ValueError("Message IDs must be integers")
    for word in seen | set(native_words):
        model.split(word)
    initial_fresh, initial_seen, initial_action = sorted(fresh), sorted(seen), sorted(action.items())
    t0 = time.perf_counter()
    prepared = prepare(scenario, native_words)
    preparation_seconds = time.perf_counter() - t0
    prior, cache = Counter(native_words), dict(prepared[1])
    t0 = time.perf_counter()
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, 128)
    if not np.array_equal(code.information, model.code.information):
        raise ValueError("Query code does not match the scenario encoder")
    query_code_setup_seconds = time.perf_counter() - t0
    query_budget = scenario.k + 5
    queries, refits, sweeps = [], [], []
    scl_seconds = llr_seconds = ranking_seconds = readout_seconds = audit_seconds = conversion_seconds = 0.
    atom_seconds = residual_seconds = bank_update_seconds = 0.
    stop = "sweep_cap"

    def residual():
        nonlocal atom_seconds, residual_seconds
        t0 = time.perf_counter()
        differences = [(word, action[word] - prior[word]) for word in sorted(action.keys() | prior.keys())
                       if action[word] != prior[word]]
        for word, _ in differences:
            if word not in cache:
                pattern, values = model.symbols(word)
                cache[word] = model.positions[pattern], values
        atom_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        result = prepared[0].copy()
        for word, difference in differences:
            positions, values = cache[word]
            result[positions] -= difference * values
        residual_seconds += time.perf_counter() - t0
        return result

    for sweep in range(3):
        start_queries, start_seen, start_refits = len(queries), len(seen), len(refits)
        raw = residual()
        t0 = time.perf_counter()
        scores = np.abs(raw[model.positions]).sum(1)
        patterns = np.argsort(-scores, kind="stable")[:min(model.p, query_budget)].tolist()
        ranking_seconds += time.perf_counter() - t0
        for pattern in patterns:
            raw = residual()
            t0 = time.perf_counter()
            before_hash = action_hash(action)
            audit_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            llr, context = cavity_query(scenario, action, raw, pattern)
            preparation = time.perf_counter() - t0
            llr_seconds += preparation
            t0 = time.perf_counter()
            llr_hash = hashlib.sha256(llr.tobytes()).hexdigest()
            audit_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            payloads, _ = code.decode_list(llr)
            decoding_seconds = time.perf_counter() - t0
            scl_seconds += decoding_seconds
            t0 = time.perf_counter()
            found = [model.word(pattern, payload) for payload in payloads]
            conversion_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            new_ids = sorted(set(found) - seen)
            fresh.update(found)
            seen.update(found)
            update_seconds = time.perf_counter() - t0
            bank_update_seconds += update_seconds
            refit_index = None
            if new_ids:
                t0 = time.perf_counter()
                action, readout = count_action(scenario, prepared, native_ids, fresh)
                seconds = time.perf_counter() - t0
                readout_seconds += seconds
                if any(not isinstance(count, (int, np.integer)) or count < 0 for count in action.values()):
                    raise AssertionError("Legacy readout returned invalid counts")
                if action.total() > scenario.k:
                    raise AssertionError("Legacy readout exceeded known K")
                refit_index = len(refits)
                refits.append({"sweep": sweep, "query": len(queries), "new_ids": new_ids,
                               "fresh_size": len(fresh), "meta": readout, "action": sorted(action.items()),
                               "pre_action_sha256": before_hash, "post_action_sha256": action_hash(action),
                               "seconds": seconds})
            queries.append({"query": len(queries), "sweep": sweep, "stage": "ranked_patterns", "pattern": pattern,
                            "list_size": 128, **context, "pre_action_sha256": before_hash, "llr_sha256": llr_hash,
                            "ids": found, "new_ids": new_ids, "refit_index": refit_index,
                            "fresh_size": len(fresh), "llr_seconds": preparation, "scl_seconds": decoding_seconds,
                            "bank_update_seconds": update_seconds})
            if progress is not None and len(queries) % 25 == 0:
                progress({"mode": "legacy", "sweep": sweep, "queries": len(queries), "bank_size": len(seen),
                          "output_count": action.total(), "elapsed_seconds": time.perf_counter() - started})
        new_seen = len(seen) - start_seen
        sweeps.append({"sweep": sweep, "ranked_patterns": patterns, "queries": len(queries) - start_queries,
                       "new_ids": new_seen, "refits": len(refits) - start_refits, "output_count": action.total(),
                       "bank_size": len(seen), "complete_sweep": True})
        if progress is not None:
            progress({"mode": "legacy", "sweep": sweep, "sweep_complete": True, "queries": len(queries),
                      "new_ids": new_seen, "output_count": action.total(), "elapsed_seconds": time.perf_counter() - started})
        if not new_seen:
            stop = "full_sweep_no_new_ids"
            break
    seconds = time.perf_counter() - started
    charged = (preparation_seconds + query_code_setup_seconds + scl_seconds + llr_seconds + ranking_seconds
               + readout_seconds + audit_seconds + conversion_seconds + atom_seconds + residual_seconds + bank_update_seconds)
    meta = {"mode": "legacy", "list_size": 128, "query_budget_per_sweep": query_budget,
            "initial_action": initial_action, "native_accepted": native_words, "native_valid_ids": sorted(native_ids),
            "initial_fresh_ids": initial_fresh, "initial_seen_bank": initial_seen, "final_fresh_ids": sorted(fresh),
            "sweeps": sweeps, "queries": queries, "refits": refits, "complete": True, "stop": stop,
            "sweep_cap_with_new_ids": stop == "sweep_cap" and bool(sweeps and sweeps[-1]["new_ids"]),
            "preparation_seconds": preparation_seconds, "preparation_internal_seconds": prepared[-1],
            "query_code_setup_seconds": query_code_setup_seconds, "scl_seconds": scl_seconds, "llr_seconds": llr_seconds,
            "ranking_seconds": ranking_seconds, "atom_construction_seconds": atom_seconds,
            "residual_construction_seconds": residual_seconds, "readout_seconds": readout_seconds,
            "audit_seconds": audit_seconds, "candidate_conversion_seconds": conversion_seconds,
            "bank_update_seconds": bank_update_seconds, "other_seconds": seconds - charged, "seconds": seconds,
            "final_bank_size": len(seen), "cached_atoms": len(cache),
            "scope": "Unchanged native-anchored weak-two/top-ten count readout; complete query bank retained for evaluation",
            "completion_scope": "Declared query budget completed, not complete discovery or globally optimal readout"}
    return action, seen, meta
