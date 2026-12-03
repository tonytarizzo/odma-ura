"""DEC-38 on a known, prefix-indexed power allocation with unit IID-mean packet energy."""

from collections import Counter
import copy
from itertools import combinations_with_replacement
import math
import time

import numpy as np
from scipy.special import gammaln, softmax

from baselines.polar import PolarCode
from framework.polar_conditional_serial import native
from framework.polar_count_feedback import continue_feedback, support_completion
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_serial_repair import finish
from framework.polar_tractable import PolarModel, PolarScenario, Work, sparse_readout


def make_model(code, positions, amplitudes, n):
    """Use the same polar code and known ODMA positions, retaining physical class energies."""
    amplitudes = np.asarray(amplitudes, dtype=float)
    if amplitudes.ndim != 2 or np.any(amplitudes <= 0) or not np.isfinite(amplitudes).all():
        raise ValueError("Expected finite positive physical chip amplitudes")
    energy = np.einsum("ij,ij->i", amplitudes, amplitudes)
    if abs(float(energy.mean()) - 1.) > 5e-14:
        raise ValueError("The IID source must have mean packet energy one")
    model = PolarModel(code, positions, amplitudes / np.sqrt(energy)[:, None], n)
    model.amplitudes = amplitudes.copy()
    model.pattern_energy = energy
    fixed = np.asarray(model.keys, dtype=object) == 0
    model.mean.fill(0.)
    np.add.at(model.mean, model.positions[:, fixed].ravel(), model.amplitudes[:, fixed].ravel() / model.p)
    return model


def _rollback_fit(s, initial_residual, atoms, initial, weak, candidates):
    model, variance = s.model, s.noise_var
    residual, trusted = initial_residual.copy(), initial.copy()
    for word in weak:
        del trusted[word]
        indices, values = atoms[word]
        residual[indices] += values
    ids = set(weak) | candidates
    for word in ids - atoms.keys():
        pattern, values = model.symbols(word)
        atoms[word] = model.positions[pattern], values
    half = {w: model.pattern_energy[w >> model.b] * .5 for w in ids}
    dots = {w: float(residual[atoms[w][0]] @ atoms[w][1]) for w in ids}
    ranked = sorted(ids - set(weak), key=lambda w: (-(dots[w] - half[w]) / variance + math.log1p(trusted[w]), w))
    words = weak + ranked[:10-len(weak)]
    h = s.k - trusted.total()
    if h > 6 or h > len(words):
        action, left = initial.copy(), initial_residual.copy()
        for _ in range(s.k - action.total()):
            if not words:
                break
            gain = [(left[atoms[w][0]] @ atoms[w][1] - half[w]) / variance - math.log1p(action[w]) for w in words]
            j = int(np.argmax(gain))
            if gain[j] <= 0:
                break
            word = words[j]
            action[word] += 1
            left[atoms[word][0]] -= atoms[word][1]
        return action, dict(mode="partial", states=0, h=h, words=len(words))
    if not h:
        return trusted, dict(mode="conditional", states=1, h=0, words=len(words))
    support, inverse = np.unique(np.concatenate([atoms[w][0] for w in words]), return_inverse=True)
    matrix = np.zeros((len(words), len(support)))
    matrix[np.arange(len(words))[:, None], inverse.reshape(len(words), -1)] = np.stack([atoms[w][1] for w in words])
    gram, field = matrix @ matrix.T, np.array([dots[w] for w in words])
    tuples = np.asarray(list(combinations_with_replacement(range(len(words)), h)))
    freq = np.zeros((len(tuples), len(words)), dtype=int)
    for column in tuples.T:
        freq[np.arange(len(tuples)), column] += 1
    base = np.array([trusted[w] for w in words])
    logw = (freq @ field - .5 * np.sum((freq @ gram)*freq, axis=1)) / variance - gammaln(1 + base + freq).sum(1)
    extras, _ = sparse_readout(tuples.tolist(), softmax(logw), h)
    return trusted + Counter({words[j]: c for j, c in extras.items()}), dict(mode="conditional", states=len(tuples), h=h, words=len(words))


def rollback(s, accepted, valid_ids):
    """Original four eight-pattern batches with class-energy-correct deletion and addition costs."""
    start = time.perf_counter()
    model, initial = s.model, Counter(accepted)
    atoms, initial_residual = {}, s.y.copy()
    for word in initial:
        pattern, values = model.symbols(word)
        atoms[word] = model.positions[pattern], values
        initial_residual[model.positions[pattern]] -= values
    def half(w):
        return .5 * model.pattern_energy[w >> model.b]
    corr = {w: float(initial_residual[idx] @ values) for w, (idx, values) in atoms.items()}
    weak = sorted(initial, key=lambda w: (corr[w] + half(w), w))[:2]
    repeated = {w for w in initial if corr[w] > half(w) + s.noise_var * math.log(2)}
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, 512)
    action, fresh, tested, batches, stalled = initial.copy(), set(), {}, [], True
    for step in range(4):
        residual = initial_residual.copy()
        for w in action.keys() | initial.keys():
            delta = action[w] - initial[w]
            if delta:
                idx, val = atoms[w]
                residual[idx] -= delta * val
        released = []
        if stalled and step in (1, 3):
            released = sorted(action, key=lambda w: (float(residual[atoms[w][0]] @ atoms[w][1]) + half(w), w))[:step//2 + 1]
            for w in released:
                residual[atoms[w][0]] += atoms[w][1]
        effective = action - Counter(released)
        visited = tested.setdefault(tuple(sorted(effective.items())), set())
        ranked = Work(model).patterns(residual, len(visited) + 8)
        selected = [int(p) for p in ranked if p not in visited][:8]
        if len(selected) != 8:
            raise ValueError("Rollback needs at least 32 distinct placements")
        visited.update(selected)
        variance = s.noise_var + max(0, s.k-effective.total()-1) / model.n
        found = set()
        for p in selected:
            llr = 2 * model.amplitudes[p] * residual[model.positions[p]] / variance
            payloads, _ = code.decode_list(llr)
            found.update(model.word(p, u) for u in payloads)
        new = sorted(found - fresh)
        fresh.update(found)
        previous = action
        action, readout = _rollback_fit(s, initial_residual, atoms, initial, weak, repeated | fresh | (set(valid_ids) - initial.keys()))
        stalled = action == previous
        batches.append(dict(released=released, patterns=selected, new_ids=new, changes=(action-previous).total()
                            + (previous-action).total(), readout=readout))
    return action, fresh, batches, time.perf_counter()-start


def run(scenario):
    """Run all DEC-38 stages and return a sparse, multiplicity-aware complete-message action."""
    start = time.perf_counter()
    model = scenario.model
    if not isinstance(scenario, PolarScenario) or type(model.code) is not PolarCode or model.code.list_size != 128:
        raise ValueError("Expected the ordinary width-128 polar encoder and IID real scalar scenario")
    if not hasattr(model, "pattern_energy") or model.B != 100 or model.p < 32:
        raise ValueError("Expected the mean-unit power model for B100")
    fast = copy.copy(model)
    fast.code = RepetitionPolarCode(model.b, model.code.n, model.code.crc_bits, 128)
    if not np.array_equal(fast.code.information, model.code.information):
        raise ValueError("Fast native SCL has an incompatible polar information set")
    s = PolarScenario(fast, scenario.y, scenario.k, scenario.noise_var)
    accepted, first = native(s)
    initial, fresh, batches, seconds = rollback(s, list(accepted), first["valid_ids"])
    base_bank = set(first["valid_ids"]).union(fresh, initial)
    fitted, bank, trace = continue_feedback(s, initial, base_bank, memoize=True, progress_extra_sweep=True, count_growth=True)
    action, completion = support_completion(s, fitted, bank)
    meta = dict(native=first, native_accepted=list(accepted), rollback_seconds=seconds, rollback_batches=batches,
                rollback_action=sorted(initial.items()), base_bank=sorted(base_bank), bank=sorted(bank),
                cancellation_action=sorted(fitted.items()), continuation=trace, support_completion=completion,
                complete_support=True, complete=trace["complete"])
    action, meta = finish(scenario, action, meta)
    # With m bank words, |E_out-1| <= m max_p |E_p-1|/(2^B-m) in the normalized source.
    # This gate audits every bank in the nested trajectory by checking the largest one.
    size = len(meta["bank"])
    correction = size * float(np.max(np.abs(model.pattern_energy - 1.))) / ((1 << model.B) - size)
    if correction >= np.finfo(float).eps / 4:
        raise ArithmeticError("Outside-source energy correction exceeds B100 rounding bound")
    if any(type(w) is not int or not 0 <= w < 1 << model.B or type(c) is not int or c <= 0 for w, c in action.items()) or sum(action.values()) > s.k:
        raise ValueError("Invalid complete-message count action")
    return action, {**meta, "catalogue_id": "DEC-38-transfer", "outside_energy_correction_bound": correction,
                    "native_demapper": "conditional_serial", "total_seconds": time.perf_counter() - start}
