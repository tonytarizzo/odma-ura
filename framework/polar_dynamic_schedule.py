"""Same-budget current-residual pattern allocation after actual CountBank count changes."""

import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, cavity_query
from framework.polar_count_feedback import PayloadMemo, support_completion
from framework.polar_full_pattern import CountBank


def continue_dynamic(scenario, initial, ids, *, progress=None):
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
    decoder = PayloadMemo(code, True)
    query_code_setup_seconds = time.perf_counter() - t0
    query_budget = scenario.k + 5
    queries, refits, sweeps, rankings = [], [], [], []
    llr_seconds = ranking_seconds = bank_update_seconds = audit_seconds = conversion_seconds = 0.
    complete = first_refit["converged"]
    stop = "sweep_cap" if complete else "initial_move_cap"
    for sweep in range(3 if complete else 0):
        start_queries, start_ids, start_refits = len(queries), len(bank.words), len(refits)
        patterns, visited, refresh = [], np.zeros(model.p, dtype=bool), True
        for slot in range(min(model.p, query_budget)):
            t0 = time.perf_counter()
            if refresh:
                score = np.abs(bank.last_raw_residual[model.positions]).sum(1)
                order = np.argsort(-score, kind="stable")
                cursor = 0
                rankings.append({"query": len(queries), "sweep": sweep,
                                 "reason": "block_start" if slot == 0 else "action_change",
                                 "action_sha256": action_hash(action)})
            while visited[order[cursor]]:
                cursor += 1
            pattern = int(order[cursor])
            visited[pattern] = True
            patterns.append(pattern)
            ranking_seconds += time.perf_counter() - t0
            refresh = False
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
            before_decode = decoder.decode_seconds
            payloads, _ = decoder.decode_list(llr)
            decode_seconds = decoder.decode_seconds - before_decode
            t0 = time.perf_counter()
            found = [model.word(pattern, payload) for payload in payloads]
            conversion_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            fresh, _ = bank.extend(found)
            update_seconds = time.perf_counter() - t0
            bank_update_seconds += update_seconds
            refit_index = None
            if fresh:
                previous_action = action
                action, fitted = bank.refit(action, max_moves=2000)
                refresh = action != previous_action
                refit_index = len(refits)
                refits.append({"sweep": sweep, "query": len(queries), "new_ids": fresh, "meta": fitted})
                if not fitted["converged"]:
                    complete, stop = False, "count_move_cap"
            queries.append({"query": len(queries), "sweep": sweep, "stage": "ranked_patterns", "pattern": pattern,
                            "list_size": 128, **context, "pre_action_sha256": before_hash, "llr_sha256": llr_hash,
                            "ids": found, "new_ids": fresh, "refit_index": refit_index,
                            "llr_seconds": preparation_seconds, "scl_seconds": decoder.last_scl_seconds,
                            "decode_seconds": decode_seconds, "cache_hit": decoder.last_hit,
                            "ranking_index": len(rankings) - 1, "selection_score": float(score[pattern]),
                            "bank_update_seconds": update_seconds})
            if progress is not None and len(queries) % 25 == 0:
                progress({"mode": "dynamic_raw128", "sweep": sweep, "queries": len(queries),
                          "actual_scl_calls": decoder.calls, "cache_hits": decoder.hits, "bank_size": len(bank.words),
                          "output_count": action.total(), "elapsed_seconds": time.perf_counter() - started})
            if not complete:
                break
        new_ids = len(bank.words) - start_ids
        sweeps.append({"sweep": sweep, "id_queue": [], "withdrawn_ids_skipped": [], "ranked_patterns": patterns,
                       "queries": len(queries) - start_queries, "new_ids": new_ids,
                       "moves": sum(len(row["meta"]["moves"]) for row in refits[start_refits:]),
                       "output_count": action.total(), "bank_size": len(bank.words), "complete_sweep": complete})
        if progress is not None:
            progress({"mode": "dynamic_raw128", "sweep": sweep, "sweep_complete": complete,
                      "queries": len(queries), "new_ids": new_ids, "output_count": action.total(),
                      "actual_scl_calls": decoder.calls, "cache_hits": decoder.hits,
                      "elapsed_seconds": time.perf_counter() - started})
        if not complete:
            break
        if not new_ids:
            stop = "full_sweep_no_new_ids"
            break
    seconds = time.perf_counter() - started
    count_refit_seconds = first_refit["seconds"] + sum(row["meta"]["seconds"] for row in refits)
    charged = (initial_bank_seconds + query_code_setup_seconds + count_refit_seconds + decoder.decode_seconds + llr_seconds
               + ranking_seconds + bank_update_seconds + audit_seconds + conversion_seconds)
    meta = {"mode": "dynamic_raw128", "memoized": True, "list_size": 128, "query_budget_per_sweep": query_budget,
            "initial_refit_action": sorted(refit_only.items()), "initial_refit": first_refit,
            "sweeps": sweeps, "queries": queries, "refits": refits, "rankings": rankings, "complete": complete, "stop": stop,
            "sweep_cap_with_new_ids": stop == "sweep_cap" and bool(sweeps and sweeps[-1]["new_ids"]),
            **decoder.stats(), "llr_seconds": llr_seconds, "ranking_seconds": ranking_seconds,
            "query_code_setup_seconds": query_code_setup_seconds, "initial_bank_seconds": initial_bank_seconds,
            "bank_update_seconds": bank_update_seconds, "bank_construction_seconds": bank.construction_seconds,
            "count_refit_seconds": count_refit_seconds, "audit_seconds": audit_seconds,
            "candidate_conversion_seconds": conversion_seconds, "other_seconds": seconds - charged,
            "seconds": seconds, "final_bank_size": len(bank.words),
            "bank_sparse_bytes": bank.matrix.data.nbytes + bank.matrix.indices.nbytes + bank.matrix.indptr.nbytes,
            "scope": "Current-residual L1 reordering after actual count changes; visited once per105-query block",
            "ranking_scope": "Direct all-pattern scores; ranked_patterns records the actual chosen sequence",
            "ranking_refreshes": len(rankings),
            "completion_scope": "Declared sweeps and count refits completed; not a global discovery or MAP certificate"}
    return action, set(bank.words), meta



def run(scenario):
    started = time.perf_counter()
    job_path = str(Path(__file__).resolve().parents[1] / "jobs/037_polar_tractable")
    if job_path not in sys.path:
        sys.path.insert(0, job_path)
    from rollback_frames import native
    from rollback_progressive import progressive
    accepted, native_meta = native(scenario)
    initial, fresh, batches, rollback_seconds = progressive(scenario, list(accepted), native_meta["valid_ids"], "ungated")
    base_bank = set(native_meta["valid_ids"]).union(fresh, initial)
    cancellation, bank, meta = continue_dynamic(scenario, initial, base_bank)
    action, completion = support_completion(scenario, cancellation, bank)
    return dict(action), {"native": native_meta, "rollback_seconds": rollback_seconds, "rollback_batches": batches,
                          "rollback_action": sorted(initial.items()), "base_bank": sorted(base_bank), "bank": sorted(bank),
                          "cancellation_action": sorted(cancellation.items()), "continuation": meta,
                          "support_completion": completion, "complete_support": True,
                          "complete": meta["complete"], "total_seconds": time.perf_counter() - started}
