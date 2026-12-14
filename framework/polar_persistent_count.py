"""Count lower bounds and chronological restart states under the unchanged physical/source objective."""

from collections import Counter
import hashlib
import math
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, cavity_query
from framework.polar_count_feedback import PayloadMemo, support_completion
from framework.polar_full_pattern import CountBank


class PinnedCountBank(CountBank):
    """Restrict a>=lower without replacing the original a! factors by residual-count factorials."""

    def __init__(self, scenario, ids, lower):
        if any(not isinstance(w, (int, np.integer)) for w in lower):
            raise ValueError("Pinned message IDs must be integers")
        if any(not isinstance(c, (int, np.integer)) or c < 0 for c in lower.values()):
            raise ValueError("Count lower bounds must be nonnegative integers")
        self.lower = Counter({int(w): int(c) for w, c in lower.items() if c})
        if self.lower.total() > scenario.k:
            raise ValueError("Count lower bounds exceed K")
        super().__init__(scenario, ids)
        if not set(self.lower) <= set(self.words):
            raise ValueError("Pinned IDs must already belong to the historical bank")

    def vector(self, action):
        counts = super().vector(action)
        if any(counts[self.index[w]] < count for w, count in self.lower.items()):
            raise ValueError("Initial action violates its count lower bound")
        return counts

    def objective(self, counts):
        value = super().objective(counts)
        return -np.inf if any(counts[self.index[w]] < count for w, count in self.lower.items()) else value

    def release(self):
        self.lower.clear()

    def gains(self, counts, residual, gram_cache):
        lower = np.array([self.lower[w] for w in self.words], dtype=np.int64)
        if np.any(counts < lower):
            raise ValueError("Current counts violate their lower bound")
        h = self.scenario.k - int(counts.sum())
        variance = self.scenario.noise_var + h * self.kappa
        square = float(residual @ residual)
        dots = np.asarray(self.matrix.T @ residual).ravel()
        centered_dots = dots - float(residual @ self.mean)
        droppable = np.flatnonzero(counts > lower)
        candidate_evaluations, best = 0, (0., "none", -1, -1)
        if h and len(counts):
            smaller = self.scenario.noise_var + (h - 1) * self.kappa
            common = -.5 * self.model.n * math.log1p(-self.kappa / variance)
            common -= .5 * square * self.kappa / (variance * smaller)
            values = common + (centered_dots - .5 * self.centered_norms) / smaller
            values += math.log(h) - np.log(counts + 1) - self.log_outside
            j = int(np.argmax(values))
            if values[j] > best[0]:
                best = (float(values[j]), "add", -1, j)
            candidate_evaluations += len(counts)
        if len(droppable):
            larger = self.scenario.noise_var + (h + 1) * self.kappa
            common = -.5 * self.model.n * math.log1p(self.kappa / variance)
            common += .5 * square * self.kappa / (variance * larger)
            values = common - (centered_dots[droppable] + .5 * self.centered_norms[droppable]) / larger
            values += np.log(counts[droppable]) + self.log_outside - math.log(h + 1)
            j = int(np.argmax(values))
            if values[j] > best[0]:
                best = (float(values[j]), "drop", int(droppable[j]), -1)
            candidate_evaluations += len(droppable)
        for old in list(gram_cache):
            if counts[old] <= lower[old]:
                del gram_cache[old]
        gram_rows = 0
        for old in droppable:
            old = int(old)
            if old not in gram_cache:
                gram_cache[old] = (self.matrix.T @ self.matrix[:, old]).toarray().ravel()
                gram_rows += 1
            difference_norm = self.norms + self.norms[old] - 2 * gram_cache[old]
            values = (dots - dots[old] - .5 * difference_norm) / variance
            values += math.log(int(counts[old])) - np.log(counts + 1)
            values[old] = -np.inf
            if len(values):
                new = int(np.argmax(values))
                if values[new] > best[0]:
                    best = (float(values[new]), "swap", old, new)
            candidate_evaluations += max(0, len(counts) - 1)
        return best, {"candidate_gain_evaluations": candidate_evaluations, "gram_rows_constructed": gram_rows}


def historical_candidates(scenario, initial, ids, meta, terminal):
    """Return eligible pre-move states ordered by gain, logical query time, move index and word ID."""
    def checked_action(value):
        if any(not isinstance(c, (int, np.integer)) or c < 0 for c in value.values()):
            raise ValueError("History actions require nonnegative integer counts")
        result = Counter({int(w): int(c) for w, c in value.items() if c})
        if result.total() > scenario.k:
            raise ValueError("History action exceeds K")
        return result

    bank = set(ids).union(initial)
    if any(not isinstance(w, (int, np.integer)) for w in bank | set(terminal)):
        raise ValueError("History IDs must be integers")
    for word in bank | set(terminal):
        scenario.model.split(word)
    action, final = checked_action(initial), checked_action(terminal)
    if meta["mode"] != "raw128":
        raise ValueError("Historical restart currently requires the raw128 primary trajectory")
    candidates = []

    def moves(fit, query, refit):
        nonlocal action
        if fit["bank_size"] != len(bank):
            raise ValueError("Historical refit received a future or incomplete candidate bank")
        for index, move in enumerate(fit["moves"]):
            old, new, kind, gain = move["old"], move["new"], move["kind"], move["gain"]
            if kind not in ("add", "drop", "swap") or (old is None) != (kind == "add") or (new is None) != (kind == "drop"):
                raise ValueError("Invalid saved count move")
            if not np.isfinite(gain) or gain <= 0 or old == new:
                raise ValueError("History must contain actual positive-gain count moves")
            if old is not None:
                if old not in bank or action[old] < 1:
                    raise ValueError("Saved removal has no current copy")
                threshold = action[old]
                if final[old] < threshold:
                    candidates.append({"word": int(old), "threshold": threshold, "gain": float(gain), "kind": kind,
                                       "query": query, "refit": refit, "move": index,
                                       "action": sorted(action.items()), "bank": sorted(bank)})
                action[old] -= 1
                if not action[old]:
                    del action[old]
            if new is not None:
                if new not in bank:
                    raise ValueError("Saved addition uses a future or absent bank ID")
                action[new] += 1
            if action.total() > scenario.k or move["outside_count"] != scenario.k - action.total():
                raise ValueError("Saved count move violates its output/outside-count contract")
        if fit["outside_count"] != scenario.k - action.total():
            raise ValueError("Saved refit outside count disagrees with its action")

    moves(meta["initial_refit"], -1, -1)
    if action != Counter(dict(meta["initial_refit_action"])):
        raise ValueError("Initial refit does not reconstruct its saved action")
    refit = 0
    for index, query in enumerate(meta["queries"]):
        if query["query"] != index or query["pre_action_sha256"] != action_hash(action):
            raise ValueError("Saved query action or chronological index disagrees")
        returned = query["ids"]
        if any(not isinstance(w, (int, np.integer)) for w in returned):
            raise ValueError("Saved query IDs must be integers")
        for word in returned:
            if scenario.model.split(word)[0] != query["pattern"]:
                raise ValueError("Saved candidate belongs to another ODMA pattern")
        fresh = sorted(set(returned) - bank)
        if fresh != query["new_ids"]:
            raise ValueError("Saved query has inconsistent chronological candidate support")
        bank.update(returned)
        if fresh:
            if query["refit_index"] != refit or refit >= len(meta["refits"]):
                raise ValueError("Saved query/refit order disagrees")
            saved = meta["refits"][refit]
            if saved["query"] != index or saved["new_ids"] != fresh:
                raise ValueError("Saved refit lacks its triggering candidates")
            moves(saved["meta"], index, refit)
            refit += 1
        elif query["refit_index"] is not None:
            raise ValueError("A no-new-ID query cannot trigger the recorded primary refit")
    if refit != len(meta["refits"]) or action != final or meta["final_bank_size"] != len(bank):
        raise ValueError("Historical moves do not reconstruct the primary terminal cancellation state")
    return sorted(candidates, key=lambda row: (row["gain"], row["query"], row["move"], row["word"]))


MODES = ("persistent", "one_query", "historical", "terminal128", "terminal512")


def branch(scenario, event, terminal_action, terminal_bank, primary_queries, *, mode):
    """One fixed historical/terminal query window, then free union reconciliation and common completion."""
    started = time.perf_counter()
    if mode not in MODES:
        raise ValueError("Unknown persistent-count comparison mode")
    if any(not isinstance(w, (int, np.integer)) for w in set(terminal_bank).union(terminal_action)):
        raise ValueError("Terminal bank IDs must be integers")
    if any(not isinstance(c, (int, np.integer)) or c < 0 for c in terminal_action.values()):
        raise ValueError("Terminal counts must be nonnegative integers")
    terminal = Counter({int(w): int(c) for w, c in terminal_action.items() if c})
    final_ids = set(map(int, terminal_bank)).union(terminal)
    list_size, budget = (512, 12) if mode == "terminal512" else (128, 32)
    if event is None:
        t0 = time.perf_counter()
        completed, completion = support_completion(scenario, terminal, final_ids)
        completion_seconds = time.perf_counter() - t0
        seconds = time.perf_counter() - started
        zeros = dict.fromkeys(("initial_bank_seconds", "query_code_setup_seconds", "ranking_seconds", "llr_seconds",
            "conversion_seconds", "bank_update_seconds", "audit_seconds", "union_bank_seconds", "count_refit_seconds",
            "scl_seconds", "decode_seconds", "cache_seconds"), 0.)
        return completed, final_ids, {**zeros, "mode": mode, "event": None, "complete": True, "stop": "no_eligible_event",
            "queries": [], "refits": [], "initial_action": sorted(terminal.items()), "initial_bank": sorted(final_ids),
            "initial_lower": [], "initial_refit": None, "initial_refit_action": sorted(terminal.items()),
            "initial_refit_action_sha256": action_hash(terminal), "ranked_patterns": [], "allocation_skipped_patterns": [],
            "query_budget": budget, "list_size": list_size, "branch_action": sorted(terminal.items()),
            "branch_bank": sorted(final_ids), "reconciliation_initial_action": sorted(terminal.items()), "union_refit": None,
            "reconciled_action": sorted(terminal.items()), "completion": completion, "completion_seconds": completion_seconds,
            "actual_scl_calls": 0, "cache_hits": 0, "cache_entries": 0, "cache_data_bytes": 0, "cache_object_bytes": 0,
            "cache_bytes": 0, "other_seconds": seconds - completion_seconds, "seconds": seconds,
            "scope": "No eligible event: preserve the primary cancellation and common support-completion readout."}
    word, threshold = event["word"], event["threshold"]
    if not isinstance(threshold, (int, np.integer)) or threshold < 1 or terminal[word] >= threshold:
        raise ValueError("Selected event must cross a threshold absent from terminal cancellation counts")
    historical = Counter(dict(event["action"]))
    if historical[word] != threshold or word not in event["bank"]:
        raise ValueError("Restart state does not contain the crossed count threshold")
    model = scenario.model
    if not isinstance(model.code, PolarCode):
        raise ValueError("Persistent continuation requires the original polar code")
    if model.p < budget:
        raise ValueError("The declared branch requires enough distinct placement patterns")
    initial = terminal.copy() if mode.startswith("terminal") else historical
    initial_ids = final_ids if mode.startswith("terminal") else set(event["bank"])
    lower = {word: int(threshold)} if mode in ("persistent", "one_query") else {}
    t0 = time.perf_counter()
    bank = PinnedCountBank(scenario, initial_ids, lower)
    initial_bank_seconds = time.perf_counter() - t0
    action, initial_fit = bank.refit(initial, max_moves=2000)
    initial_refit_action = sorted(action.items())
    complete, stop = initial_fit["converged"], "query_budget"
    if not complete:
        stop = "initial_move_cap"
    t0 = time.perf_counter()
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, list_size)
    if not np.array_equal(code.information, model.code.information):
        raise ValueError("Branch SCL code differs from the actual encoder")
    decoder = PayloadMemo(code)
    query_code_setup_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    primary_contexts = {(q["list_size"], q["pattern"], q["pre_action_sha256"]) for q in primary_queries}
    initial_hash = action_hash(action)
    order = np.argsort(-np.abs(bank.last_raw_residual[model.positions]).sum(1), kind="stable").tolist()
    skipped, queue = [], []
    for pattern in order:
        if mode == "terminal128" and (list_size, pattern, initial_hash) in primary_contexts:
            skipped.append(pattern)
            continue
        queue.append(pattern)
        if len(queue) == budget:
            break
    ranking_seconds = time.perf_counter() - t0
    if len(queue) != budget:
        raise ValueError("Fewer unqueried terminal contexts than the declared query window")
    queries, refits = [], []
    llr_seconds = conversion_seconds = bank_update_seconds = audit_seconds = 0.

    def fit(phase, query):
        nonlocal action, complete, stop
        bounds = sorted(bank.lower.items())
        before = action_hash(action)
        action, fitted = bank.refit(action, max_moves=2000)
        refits.append({"query": query, "phase": phase, "lower": bounds, "pre_action_sha256": before,
                       "action": sorted(action.items()), "meta": fitted})
        if not fitted["converged"]:
            complete, stop = False, "count_move_cap"

    for index, pattern in enumerate(queue if complete else []):
        t0 = time.perf_counter()
        before = action_hash(action)
        bounds = sorted(bank.lower.items())
        seen = (list_size, pattern, before) in primary_contexts
        audit_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        llr, context = cavity_query(scenario, action, bank.last_raw_residual, pattern)
        llr_time = time.perf_counter() - t0
        llr_seconds += llr_time
        t0 = time.perf_counter()
        llr_hash = hashlib.sha256(llr.tobytes()).hexdigest()
        audit_seconds += time.perf_counter() - t0
        before_decode = decoder.decode_seconds
        payloads, _ = decoder.decode_list(llr)
        decode_time = decoder.decode_seconds - before_decode
        t0 = time.perf_counter()
        found = [model.word(pattern, payload) for payload in payloads]
        conversion_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        fresh, _ = bank.extend(found)
        update_time = time.perf_counter() - t0
        bank_update_seconds += update_time
        first_refit = len(refits)
        if fresh:
            fit("new_ids", index)
        if mode == "one_query" and index == 0:
            bank.release()
            fit("release", index)
        queries.append({"query": index, "pattern": pattern, "list_size": list_size, "lower": bounds,
            "pre_action_sha256": before, "primary_context_seen": seen, "llr_sha256": llr_hash,
            "ids": found, "new_ids": fresh, "refit_indices": list(range(first_refit, len(refits))), **context,
            "cache_hit": decoder.last_hit, "scl_seconds": decoder.last_scl_seconds, "decode_seconds": decode_time,
            "llr_seconds": llr_time, "bank_update_seconds": update_time})
        if not complete:
            break
    branch_action, branch_ids = action.copy(), set(bank.words)
    bank.release()
    t0 = time.perf_counter()
    union = CountBank(scenario, final_ids.union(branch_ids))
    union_bank_seconds = time.perf_counter() - t0
    reconciled, final_fit = union.refit(terminal, max_moves=2000)
    if not final_fit["converged"]:
        complete, stop = False, "union_move_cap"
    t0 = time.perf_counter()
    completed, completion = support_completion(scenario, reconciled, union.words)
    completion_seconds = time.perf_counter() - t0
    seconds = time.perf_counter() - started
    refit_seconds = initial_fit["seconds"] + sum(r["meta"]["seconds"] for r in refits) + final_fit["seconds"]
    charged = (initial_bank_seconds + query_code_setup_seconds + ranking_seconds + decoder.decode_seconds + llr_seconds
               + conversion_seconds + bank_update_seconds + audit_seconds + union_bank_seconds + refit_seconds + completion_seconds)
    return completed, set(union.words), {"mode": mode, "event": event, "complete": complete, "stop": stop,
        "initial_action": sorted(initial.items()), "initial_bank": sorted(initial_ids), "initial_lower": sorted(lower.items()),
        "initial_refit": initial_fit, "initial_refit_action": initial_refit_action, "initial_refit_action_sha256": initial_hash,
        "ranked_patterns": queue, "allocation_skipped_patterns": skipped, "query_budget": budget, "list_size": list_size,
        "queries": queries, "refits": refits, "branch_action": sorted(branch_action.items()), "branch_bank": sorted(branch_ids),
        "reconciliation_initial_action": sorted(terminal.items()), "union_refit": final_fit,
        "reconciled_action": sorted(reconciled.items()), "completion": completion,
        "initial_bank_seconds": initial_bank_seconds, "query_code_setup_seconds": query_code_setup_seconds,
        "ranking_seconds": ranking_seconds, "llr_seconds": llr_seconds, "conversion_seconds": conversion_seconds,
        "bank_update_seconds": bank_update_seconds, "audit_seconds": audit_seconds, "union_bank_seconds": union_bank_seconds,
        "count_refit_seconds": refit_seconds, "completion_seconds": completion_seconds, **decoder.stats(),
        "other_seconds": seconds - charged, "seconds": seconds,
        "scope": "Historical lower-bound search only; all final counts use a free full-union fit from primary terminal counts."}
