"""Independent cavity/raw discovery trajectories reconciled once by the common physical count objective."""

from collections import Counter
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, cavity_query, continue_cavity
from framework.polar_full_pattern import CountBank


def continue_complementary(scenario, initial, ids, progress=None):
    started = time.perf_counter()
    common_action, common_bank = Counter(initial), set(ids).union(initial)
    branches, union = {}, set(common_bank)
    for mode in ("all_ids", "raw128"):
        t0 = time.perf_counter()
        action, bank, meta = continue_cavity(scenario, common_action.copy(), common_bank.copy(), mode=mode, progress=progress)
        wall_seconds = time.perf_counter() - t0
        branches[mode] = {"action": sorted(action.items()), "bank": sorted(bank), "meta": meta,
                          "wall_seconds": wall_seconds, "initial_action_sha256": action_hash(common_action)}
    merge_started = time.perf_counter()
    for branch in branches.values():
        union.update(branch["bank"])
    union_seconds = time.perf_counter() - merge_started
    t0 = time.perf_counter()
    bank = CountBank(scenario, union)
    bank_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    action, fitted = bank.refit(common_action.copy(), max_moves=2000)
    refit_wall_seconds = time.perf_counter() - t0
    merge = {"union_seconds": union_seconds, "bank_construction_seconds": bank_seconds,
             "refit_seconds": fitted["seconds"], "refit_wall_seconds": refit_wall_seconds, "meta": fitted,
             "converged": fitted["converged"], "initial_action_sha256": action_hash(common_action),
             "seconds": time.perf_counter() - merge_started, "bank_size": len(bank.words),
             "bank_sparse_bytes": bank.matrix.data.nbytes + bank.matrix.indices.nbytes + bank.matrix.indptr.nbytes}
    complete = all(branch["meta"]["complete"] for branch in branches.values()) and fitted["converged"]
    meta = {"branches": branches, "merge": merge, "complete": complete,
            "initial_action": sorted(common_action.items()), "initial_bank": sorted(common_bank),
            "seconds": time.perf_counter() - started, "final_bank_size": len(bank.words),
            "scope": "Full candidate union, one common-rollback local count fit; reused observations are not independent evidence"}
    if progress is not None:
        progress({"mode": "complementary", "phase": "merge", "complete": complete,
                  "bank_size": len(bank.words), "output_count": action.total(), "elapsed_seconds": meta["seconds"]})
    return action, set(bank.words), meta


def continue_raw210(scenario, initial, ids, progress=None):
    started = time.perf_counter()
    model = scenario.model
    if not isinstance(model.code, PolarCode):
        raise ValueError("This continuation is for the original polar encoder")
    t0 = time.perf_counter()
    bank = CountBank(scenario, set(ids).union(initial))
    initial_bank_seconds = time.perf_counter() - t0
    action, first_refit = bank.refit(initial, max_moves=2000)
    refit_only = action.copy()
    t0 = time.perf_counter()
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, 128)
    if not np.array_equal(code.information, model.code.information):
        raise ValueError("Query code does not match the scenario encoder")
    query_code_setup_seconds = time.perf_counter() - t0
    query_budget = 2 * (scenario.k + 5)
    queries, refits, sweeps = [], [], []
    scl_seconds = llr_seconds = ranking_seconds = bank_update_seconds = audit_seconds = conversion_seconds = 0.
    complete = first_refit["converged"]
    stop = "sweep_cap" if complete else "initial_move_cap"
    for sweep in range(3 if complete else 0):
        start_queries, start_ids, start_refits = len(queries), len(bank.words), len(refits)
        t0 = time.perf_counter()
        score = np.abs(bank.last_raw_residual[model.positions]).sum(1)
        patterns = np.argsort(-score, kind="stable")[:min(model.p, query_budget)].tolist()
        ranking_seconds += time.perf_counter() - t0
        for pattern in patterns:
            t0 = time.perf_counter()
            before_hash = action_hash(action)
            audit_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            llr, context = cavity_query(scenario, action, bank.last_raw_residual, pattern)
            preparation_seconds = time.perf_counter() - t0
            llr_seconds += preparation_seconds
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
            fresh, _ = bank.extend(found)
            update_seconds = time.perf_counter() - t0
            bank_update_seconds += update_seconds
            refit_index = None
            if fresh:
                action, fitted = bank.refit(action, max_moves=2000)
                refit_index = len(refits)
                refits.append({"sweep": sweep, "query": len(queries), "new_ids": fresh, "meta": fitted})
                if not fitted["converged"]:
                    complete, stop = False, "count_move_cap"
            queries.append({"query": len(queries), "sweep": sweep, "stage": "ranked_patterns", "pattern": pattern,
                            "list_size": 128, **context, "pre_action_sha256": before_hash, "llr_sha256": llr_hash,
                            "ids": found, "new_ids": fresh, "refit_index": refit_index,
                            "llr_seconds": preparation_seconds, "scl_seconds": decoding_seconds,
                            "bank_update_seconds": update_seconds})
            if progress is not None and len(queries) % 25 == 0:
                progress({"mode": "raw210", "sweep": sweep, "queries": len(queries), "bank_size": len(bank.words),
                          "output_count": action.total(), "elapsed_seconds": time.perf_counter() - started})
            if not complete:
                break
        new_ids = len(bank.words) - start_ids
        sweeps.append({"sweep": sweep, "id_queue": [], "withdrawn_ids_skipped": [], "ranked_patterns": patterns,
                       "queries": len(queries) - start_queries, "new_ids": new_ids,
                       "moves": sum(len(row["meta"]["moves"]) for row in refits[start_refits:]),
                       "output_count": action.total(), "bank_size": len(bank.words), "complete_sweep": complete})
        if progress is not None:
            progress({"mode": "raw210", "sweep": sweep, "sweep_complete": complete, "queries": len(queries),
                      "new_ids": new_ids, "output_count": action.total(), "elapsed_seconds": time.perf_counter() - started})
        if not complete:
            break
        if not new_ids:
            stop = "full_sweep_no_new_ids"
            break
    seconds = time.perf_counter() - started
    count_refit_seconds = first_refit["seconds"] + sum(row["meta"]["seconds"] for row in refits)
    charged = (initial_bank_seconds + query_code_setup_seconds + count_refit_seconds + scl_seconds + llr_seconds
               + ranking_seconds + bank_update_seconds + audit_seconds + conversion_seconds)
    meta = {"mode": "raw210", "list_size": 128, "query_budget_per_sweep": query_budget,
            "initial_refit_action": sorted(refit_only.items()), "initial_refit": first_refit,
            "sweeps": sweeps, "queries": queries, "refits": refits, "complete": complete, "stop": stop,
            "sweep_cap_with_new_ids": stop == "sweep_cap" and bool(sweeps and sweeps[-1]["new_ids"]),
            "scl_seconds": scl_seconds, "llr_seconds": llr_seconds, "ranking_seconds": ranking_seconds,
            "query_code_setup_seconds": query_code_setup_seconds, "initial_bank_seconds": initial_bank_seconds,
            "bank_update_seconds": bank_update_seconds, "bank_construction_seconds": bank.construction_seconds,
            "count_refit_seconds": count_refit_seconds, "audit_seconds": audit_seconds,
            "candidate_conversion_seconds": conversion_seconds, "other_seconds": seconds - charged,
            "seconds": seconds, "final_bank_size": len(bank.words),
            "bank_sparse_bytes": bank.matrix.data.nbytes + bank.matrix.indices.nbytes + bank.matrix.indptr.nbytes,
            "scope": "Fixed double raw-query budget with the unchanged local count objective",
            "completion_scope": "Declared sweeps and count refits completed; not a global discovery or MAP certificate"}
    return action, set(bank.words), meta


def run(scenario, **params):
    started = time.perf_counter()
    mode, progress = params.pop("mode", "complementary"), params.pop("progress", None)
    if params or mode not in ("complementary", "raw210"):
        raise ValueError("Choose complementary or raw210 with the declared budgets")
    job_path = str(Path(__file__).resolve().parents[1] / "jobs/037_polar_tractable")
    if job_path not in sys.path:
        sys.path.insert(0, job_path)
    from rollback_frames import native
    from rollback_progressive import progressive
    accepted, native_meta = native(scenario)
    initial, fresh, batches, rollback_seconds = progressive(scenario, list(accepted), native_meta["valid_ids"], "ungated")
    base_bank = set(native_meta["valid_ids"]).union(fresh, initial)
    continuation = continue_complementary if mode == "complementary" else continue_raw210
    action, bank, meta = continuation(scenario, initial, base_bank, progress=progress)
    return dict(action), {"native": native_meta, "rollback_seconds": rollback_seconds, "rollback_batches": batches,
                          "rollback_action": sorted(initial.items()), "base_bank": sorted(base_bank), "bank": sorted(bank),
                          "continuation": meta, "total_seconds": time.perf_counter() - started}
