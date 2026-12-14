"""Bounded wide discovery on an updated residual, with one new query credit per newly fitted copy."""
from collections import Counter
import hashlib
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank


def finish(scenario, output, original, *, fixed_calls=None):
    """fixed_calls is the charged initial-residual control matched to the adaptive call count."""
    started = time.perf_counter()
    fitted = Counter(dict(original["cancellation_action"]))
    if not original["complete"] or not 0 <= fitted.total() <= scenario.k:
        raise ValueError("Require a completed prefix and legal cancellation action")
    h = scenario.k - fitted.total()
    trace = []
    meta = {**original, "terminal_queries": trace, "terminal_mode": "progressive" if fixed_calls is None else "fixed_calls"}
    if h == 0 or fixed_calls == 0:
        meta["terminal_seconds"] = time.perf_counter() - started
        return dict(output), meta
    model = scenario.model
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, 4096)
    if type(model.code) is not PolarCode or not np.array_equal(code.information, model.code.information):
        raise ValueError("Wide query and original encoder layouts differ")
    bank = CountBank(scenario, original["bank"])
    budget = min(h+1, 4) if fixed_calls is None else fixed_calls
    high_water = fitted.total()
    seen, candidates = set(), set()
    changed = True
    while len(trace) < budget and (fixed_calls is not None or fitted.total() < scenario.k):
        if changed:
            raw = scenario.y - bank.matrix @ bank.vector(fitted)
            rank = iter(np.argsort(-np.abs(raw[model.positions]).sum(axis=1), kind="stable"))
            changed = False
        for index in rank:
            p = int(index)
            llr, _ = cavity_query(scenario, fitted, raw, p)
            key = (p, llr.tobytes())
            if key not in seen:
                break
        else:
            break
        seen.add(key)
        words, _ = code.decode_list(llr)
        ids = [model.word(p,u) for u in words]
        entry = dict(pattern=p, h=scenario.k-fitted.total(), ids=ids, llr_sha256=hashlib.sha256(key[1]).hexdigest())
        if fixed_calls is None:
            fresh,_ = bank.extend(ids)
            if fresh:
                updated, fit = bank.refit(fitted)
                if not fit["converged"]:
                    raise RuntimeError("Terminal refit exhausted its move cap")
                changed = updated != fitted
                fitted = updated
                new_high = max(high_water,fitted.total())
                budget += new_high-high_water
                high_water = new_high
        else:
            candidates.update(ids)
        entry.update(after=scenario.k-fitted.total(), budget=budget)
        trace.append(entry)
    if fixed_calls is not None:
        fresh,_ = bank.extend(candidates)
        if fresh:
            fitted,fit = bank.refit(fitted)
            if not fit["converged"]:
                raise RuntimeError("Fixed-queue refit exhausted its move cap")
    else:
        assert len(trace) <= min(h+1,4)+h
    output,completion = support_completion(scenario,fitted,bank.words)
    meta.update(bank=sorted(bank.words),cancellation_action=sorted(fitted.items()),support_completion=completion,
                terminal_seconds=time.perf_counter()-started)
    return dict(output),meta
