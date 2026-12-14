"""Affine-cell polar likelihood queries and frozen grouped-beam cuts; Gaussian outside users remain approximate."""

from collections import Counter
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode, append_crc
from framework.polar_tractable import PolarModel, PolarScenario, bits
from diagnose_cell_beam import State, gaussian_score, run


def affine_rules(code, constraints):
    pivots = {}
    for key, value in constraints:
        if key < 0 or key >= 1 << code.payload_bits or value not in (0, 1):
            raise ValueError('Invalid affine payload constraint')
        while key:
            pivot = key & -key
            if pivot not in pivots:
                pivots[pivot] = (key, value)
                break
            row, rhs = pivots[pivot]
            key, value = key ^ row, value ^ rhs
        if not key and value:
            raise ValueError('Inconsistent affine payload cell')
    positions = {int(position): j for j, position in enumerate(code.information)}
    crc = append_crc(np.eye(code.payload_bits, dtype=np.uint8), code.crc_bits)[:, code.payload_bits:]
    forced = {}
    for pivot, (row, rhs) in pivots.items():
        index = code.payload_bits - pivot.bit_length()
        forced[index] = (bits(row ^ pivot, code.payload_bits), rhs)
    return positions, crc, forced, code.payload_bits - len(pivots)


def affine_scl(code, llr, constraints=(), width=128):
    """Legal affine/CRC words, with bounds on their mass under the independent channel-bit posterior.

    Discarded prefixes are disjoint cylinders in the unconstrained polar-input tree. Their total mass
    bounds omitted legal leaves; future frozen/CRC constraints can make this upper bound very loose.
    """
    llr = np.asarray(llr, dtype=float)
    if llr.shape != (code.n,) or not np.isfinite(llr).all() or not isinstance(width, int) or width < 1:
        raise ValueError('Require finite symbol LLRs and a positive integer list width')
    positions, crc, forced, free_bits = affine_rules(code, constraints)
    stats, discarded = Counter(), []

    def visit(alpha, metrics, history, start):
        length, paths = alpha.shape[1], len(metrics)
        stats['llr_entries'] += alpha.size
        if length == 1:
            index = positions.get(start, -1)
            if 0 <= index < code.payload_bits and index not in forced:
                both = metrics[:, None] + np.logaddexp(0., -alpha * np.array([1., -1.]))
                order = np.argsort(both.ravel(), kind='stable')
                selected = order[:width]
                if len(order) > width:
                    discarded.append(float(logsumexp(-both.ravel()[order[width:]])))
                    stats['pruned_prefixes'] += len(order) - width
                origins = selected // 2
                chosen = (selected % 2).astype(np.uint8)
                history = history[origins].copy()
                history[:, index] = chosen
                stats['branch_paths'] += len(order)
                return chosen[:, None], both.ravel()[selected], origins, history
            if index < 0:
                chosen = np.zeros(paths, dtype=np.uint8)
            elif index < code.payload_bits:
                coefficients, rhs = forced[index]
                chosen = ((history @ coefficients) % 2) ^ rhs
                history = history.copy()
                history[:, index] = chosen
            else:
                chosen = (history @ crc[:, index - code.payload_bits]) % 2
            stats['forced_paths'] += paths
            return (chosen[:, None], metrics + np.logaddexp(0., -(1. - 2. * chosen) * alpha[:, 0]),
                    np.arange(paths), history)
        half = length // 2
        a, b = alpha[:, :half], alpha[:, half:]
        f = np.logaddexp(0., a + b) - np.logaddexp(a, b)
        left, left_metrics, origins, left_history = visit(f, metrics, history, start)
        a, b = a[origins], b[origins]
        right, final_metrics, right_origins, history = visit(b + (1. - 2. * left) * a, left_metrics, left_history, start + half)
        encoded = np.concatenate((left[right_origins] ^ right, right), axis=1)
        return encoded, final_metrics, origins[right_origins], history

    encoded, metrics, _, payloads = visit(llr[None, :], np.zeros(1), np.zeros((1, code.payload_bits), dtype=np.uint8), 0)
    if not np.array_equal(encoded, code.encode(payloads)):
        raise AssertionError('Constrained recursion changed the physical encoder')
    order = np.argsort(metrics, kind='stable')
    lower = float(logsumexp(-metrics))
    omitted = float(logsumexp(discarded)) if discarded else -math.inf
    upper = min(0., float(np.logaddexp(lower, omitted)))
    return payloads[order], metrics[order], dict(log_mass_lower=lower, log_mass_upper=upper,
        log_omitted_upper=omitted if discarded else None, free_bits=free_bits,
        complete=not discarded, work=dict(stats))


def affine_sample(code, llr, constraints, size, rng, payloads=None):
    """Sequential full-support legal-word proposal, or evaluate it on supplied legal payloads.

    Sample each free input using its ordinary SC probability and force the affine/CRC constraints.
    The channel-mass/proposal ratio is the product of forced-bit probabilities and lies in [0,1].
    """
    llr = np.asarray(llr, dtype=float)
    if llr.shape != (code.n,) or not np.isfinite(llr).all() or not isinstance(size, int) or size < 1:
        raise ValueError('Require finite LLRs and a positive sample size')
    positions, crc, forced, _ = affine_rules(code, constraints)
    if payloads is not None:
        payloads = np.asarray(payloads, dtype=np.uint8)
        if payloads.shape != (size, code.payload_bits):
            raise ValueError('Supplied payload shape mismatch')
    history, log_q, log_ratio = np.zeros((size, code.payload_bits), dtype=np.uint8), np.zeros(size), np.zeros(size)
    stats = Counter()

    def visit(alpha, start):
        length = alpha.shape[1]
        stats['llr_entries'] += alpha.size
        if length == 1:
            index = positions.get(start, -1)
            free = 0 <= index < code.payload_bits and index not in forced
            if free:
                chosen = (payloads[:, index] if payloads is not None else
                          (np.log(rng.random(size)) >= -np.logaddexp(0., -alpha[:, 0])).astype(np.uint8))
            elif index < 0:
                chosen = np.zeros(size, dtype=np.uint8)
            elif index < code.payload_bits:
                coefficients, rhs = forced[index]
                chosen = ((history @ coefficients) % 2) ^ rhs
                if payloads is not None and not np.array_equal(chosen, payloads[:, index]):
                    raise ValueError('Supplied payload violates the affine cell')
            else:
                chosen = (history @ crc[:, index - code.payload_bits]) % 2
            if 0 <= index < code.payload_bits:
                history[:, index] = chosen
            probability = -np.logaddexp(0., -(1. - 2. * chosen) * alpha[:, 0])
            if free:
                log_q[:] += probability
            else:
                log_ratio[:] += probability
            return chosen[:, None]
        half = length // 2
        a, b = alpha[:, :half], alpha[:, half:]
        left = visit(np.logaddexp(0., a + b) - np.logaddexp(a, b), start)
        right = visit(b + (1. - 2. * left) * a, start + half)
        return np.concatenate((left ^ right, right), axis=1)

    encoded = visit(np.broadcast_to(llr, (size, code.n)), 0)
    if not np.array_equal(encoded, code.encode(history)):
        raise AssertionError('Sampling recursion changed the physical encoder')
    return history, log_q, log_ratio, dict(stats)


def affine_pair_scl(code, log_channels, constraints, width=128):
    """Existing four-symbol polar kernel, with two affine/CRC restrictions and discarded-prefix bounds."""
    log_channels = np.asarray(log_channels, dtype=float)
    if log_channels.shape != (code.n, 4) or not np.isfinite(log_channels).all() or width < 1:
        raise ValueError('Require finite four-symbol channels and positive width')
    positions, crc, _, _ = affine_rules(code, ())
    rules = [affine_rules(code, constraint) for constraint in constraints]
    if len(rules) != 2:
        raise ValueError('Require two affine cells')
    symbols = np.arange(4, dtype=np.uint8)
    xor = symbols[:, None] ^ symbols[None, :]
    stats, discarded = Counter(), []

    def visit(alpha, metrics, history, start):
        paths, length = alpha.shape[:2]
        stats['channel_entries'] += alpha.size
        if length == 1:
            index = positions.get(start, -1)
            costs = logsumexp(alpha[:, 0], axis=1)[:, None] - alpha[:, 0]
            allowed = np.ones((paths, 4), dtype=bool)
            for user, (_, _, forced, _) in enumerate(rules):
                if index < 0:
                    value = np.zeros(paths, dtype=np.uint8)
                elif index < code.payload_bits and index in forced:
                    coefficients, rhs = forced[index]
                    value = ((history[:, user] @ coefficients) % 2) ^ rhs
                elif index >= code.payload_bits:
                    value = (history[:, user] @ crc[:, index - code.payload_bits]) % 2
                else:
                    continue
                allowed &= ((symbols >> (1 - user)) & 1)[None, :] == value[:, None]
            extended = metrics[:, None] + costs
            valid = np.flatnonzero(allowed.ravel())
            order = valid[np.argsort(extended.ravel()[valid], kind='stable')]
            selected = order[:width]
            if len(order) > width:
                discarded.append(float(logsumexp(-extended.ravel()[order[width:]])))
                stats['pruned_prefixes'] += len(order) - width
            origins, chosen = selected // 4, (selected % 4).astype(np.uint8)
            history = history[origins].copy()
            if 0 <= index < code.payload_bits:
                history[:, 0, index], history[:, 1, index] = chosen >> 1, chosen & 1
            stats['legal_extensions'] += len(valid)
            return chosen[:, None], extended.ravel()[selected], origins, history
        half = length // 2
        a, b = alpha[:, :half], alpha[:, half:]
        minus = logsumexp(a[..., xor] + b[..., None, :], axis=-1)
        minus -= logsumexp(minus, axis=-1, keepdims=True)
        left, left_metrics, origins, left_history = visit(minus, metrics, history, start)
        a, b = a[origins], b[origins]
        plus = np.take_along_axis(a, left[..., None] ^ symbols, axis=-1) + b
        plus -= logsumexp(plus, axis=-1, keepdims=True)
        right, final_metrics, right_origins, history = visit(plus, left_metrics, left_history, start + half)
        return np.concatenate((left[right_origins] ^ right, right), axis=1), final_metrics, origins[right_origins], history

    normalized = log_channels - logsumexp(log_channels, axis=1, keepdims=True)
    encoded, metrics, _, payloads = visit(normalized[None], np.zeros(1), np.zeros((1, 2, code.payload_bits), dtype=np.uint8), 0)
    actual = code.encode(payloads)
    if not np.array_equal(encoded, (actual[:, 0] << 1) | actual[:, 1]):
        raise AssertionError('Joint recursion changed the physical encoder')
    lower = float(logsumexp(-metrics))
    omitted = float(logsumexp(discarded)) if discarded else -math.inf
    upper = min(0., float(np.logaddexp(lower, omitted)))
    return payloads, metrics, dict(log_mass_lower=lower, log_mass_upper=upper,
        free_bits=sum(rule[3] for rule in rules), complete=not discarded, work=dict(stats))


def difference_constraints(first, second, b):
    """Project two affine cells onto d=u xor v by eliminating u from (u,d)."""
    pivots = {}
    for key, value in (*first, *((q | (q << b), v) for q, v in second)):
        while key:
            pivot = key & -key
            if pivot not in pivots:
                pivots[pivot] = key, value
                break
            row, rhs = pivots[pivot]
            key, value = key ^ row, value ^ rhs
        if not key and value:
            raise ValueError('Empty affine pair domain')
    return tuple((row >> b, value) for pivot, (row, value) in pivots.items() if pivot >= 1 << b)


def two_cell_query(scenario, state, first, second, width=128, rule='joint'):
    if len(first.patterns) != 1 or first.patterns != second.patterns:
        raise ValueError('Joint local query requires the same fixed pattern')
    model, p = scenario.model, first.patterns[0]
    positions, amplitudes = model.positions[p], model.amplitudes[p]
    residual, variance = scenario.y - state.mean, state.variance.copy()
    for cell in (first, second):
        indices, mu, var = cell.moments(model)
        residual[indices] += mu
        variance[indices] -= var
    if np.min(variance) < scenario.noise_var * (1 - 1e-9):
        raise ValueError('Removing the queried copies fell below physical noise')
    variance = np.maximum(variance, scenario.noise_var)
    sums = np.array([2., 0., 0., -2.])
    channels = ((amplitudes * residual[positions])[:, None] * sums
                - .5 * amplitudes[:, None] ** 2 * sums ** 2) / variance[positions, None]
    tick = time.perf_counter()
    if rule == 'joint':
        payloads, metrics, meta = affine_pair_scl(model.code, channels, (first.path, second.path), width)
    elif rule == 'xor':
        restrictions = difference_constraints(first.path, second.path, model.b)
        theta = 2 * amplitudes * residual[positions] / variance[positions]
        gamma = np.logaddexp(theta, -theta) - math.log(2) - 2 * amplitudes ** 2 / variance[positions]
        differences, difference_metrics, outer = affine_scl(model.code, gamma, restrictions, width)
        payloads, leaf_mass, lower, upper, work = [], [], [], [], Counter(outer['work'])
        free_bits = affine_rules(model.code, first.path)[3] + affine_rules(model.code, second.path)[3]
        for difference, difference_metric in zip(differences, difference_metrics):
            key = model.word(0, difference)
            conditional = (*first.path, *((q, value ^ ((q & key).bit_count() & 1)) for q, value in second.path))
            llr = 2 * theta * (1 - model.code.encode(difference))
            first_words, inner_metrics, inner = affine_scl(model.code, llr, conditional, width)
            assert free_bits == outer['free_bits'] + inner['free_bits']
            second_words = first_words ^ difference
            payloads.extend(np.stack((first_words, second_words), axis=1))
            leaf_mass.extend(-difference_metric - inner_metrics)
            lower.append(-difference_metric + inner['log_mass_lower'])
            upper.append(-difference_metric + inner['log_mass_upper'])
            work.update(inner['work'])
        if outer['log_omitted_upper'] is not None:
            upper.append(outer['log_omitted_upper'])
        payloads, metrics = np.array(payloads), -np.array(leaf_mass)
        meta = dict(log_mass_lower=float(logsumexp(lower)), log_mass_upper=min(0., float(logsumexp(upper))),
                    free_bits=free_bits, difference_free_bits=outer['free_bits'], complete=not work['pruned_prefixes'],
                    difference_count=len(differences), work=dict(work))
    else:
        raise ValueError('Unknown pair search rule')
    constant = (state.log_prior - .5 * np.sum(np.log(variance) + residual ** 2 / variance)
                + logsumexp(channels, axis=1).sum() - meta['free_bits'] * math.log(2))
    return constant + meta['log_mass_lower'], constant + meta['log_mass_upper'], {
        **meta, 'seconds': time.perf_counter() - tick,
        'pairs': [[model.word(p, v) for v in pair] for pair in payloads], 'log_normalizer': float(constant),
        'leaf_log_mass': (-metrics).tolist()}


def one_cell_query(scenario, state, cell, width=128):
    """Replace one occupied cell draw by its legal discrete words; retain diagonal Gaussian outside it."""
    if len(cell.patterns) != 1:
        raise ValueError('This local query requires a fixed pattern')
    model, p = scenario.model, cell.patterns[0]
    positions, amplitudes = model.positions[p], model.amplitudes[p]
    indices, mu, var = cell.moments(model)
    residual, variance = scenario.y - state.mean, state.variance.copy()
    residual[indices] += mu
    variance[indices] -= var
    if np.min(variance) < scenario.noise_var * (1 - 1e-9):
        raise ValueError('Removing the queried copy fell below physical noise')
    variance = np.maximum(variance, scenario.noise_var)
    field = amplitudes * residual[positions] / variance[positions]
    tick = time.perf_counter()
    payloads, metrics, meta = affine_scl(model.code, 2 * field, cell.path, width)
    # Convert channel-bit posterior mass to the source-normalized Gaussian convolution.
    constant = (state.log_prior - .5 * np.sum(np.log(variance) + residual ** 2 / variance)
                - .5 * np.sum(amplitudes ** 2 / variance[positions]) + np.logaddexp(field, -field).sum()
                - meta['free_bits'] * math.log(2))
    return constant + meta['log_mass_lower'], constant + meta['log_mass_upper'], {
        **meta, 'seconds': time.perf_counter() - tick, 'words': [model.word(p, payload) for payload in payloads],
        'log_normalizer': float(constant), 'leaf_log_mass': (-metrics).tolist()}


def load_case(record, large):
    seed, snr, frame = record['seed'], record['snr'], record['frame']
    if large:
        from rollback_frames import geometry, make_frame
        model, _ = geometry(seed)
        scenario, labels = make_frame(model, seed, frame)
    else:
        folder = ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}'
        with np.load(folder / 'encoder.npz') as data:
            model = PolarModel(PolarCode(6, 32, 8), data['positions'], data['amplitudes'], 256)
        with np.load(folder / f'inputs/iid_K26_EbN0{snr}.npz') as data:
            labels = list(map(int, data['message_ids'][frame]))
            scenario = PolarScenario(model, data['y'][frame].copy(), 26, float(data['noise_var']))
    assert hashlib.sha256(scenario.y.tobytes()).hexdigest() == record['y_sha256']
    assert hashlib.sha256(model.positions.tobytes() + model.amplitudes.tobytes()).hexdigest() == record['geometry_sha256']
    return scenario, labels


def frozen_cut(scenario, record):
    snapshots = []
    def observe(step, cells, states, trace):
        snapshots.append((dict(cells), list(states), dict(trace)))
        del snapshots[:-2]
    _, meta = run(scenario, width=32, max_refinements=record['first_truth_loss']['step'], priority='density',
                  pattern_split='isolate', observer=observe)
    old_cells, parents, _ = snapshots[-2]
    trace = snapshots[-1][2]
    old_id, (left, right) = trace['parent_id'], trace['child_ids']
    cell = old_cells[old_id]
    if len(cell.patterns) != 1 or trace['split_kind'] != 'payload':
        raise ValueError('Frozen comparison requires a fixed-pattern payload split')
    children, rho = cell.split(trace['character'])
    cells = {i: c for i, c in old_cells.items() if i != old_id}
    cells.update({left: children[0], right: children[1]})
    ids, old_mu, old_var = cell.moments(scenario.model)
    child_moments = [c.moments(scenario.model) for c in children]
    assert all(np.array_equal(ids, values[0]) for values in child_moments)
    candidates = []
    for parent in parents:
        m = parent.counts.get(old_id, 0)
        for t in range(m + 1):
            prior = parent.log_prior
            if m:
                prior += (math.lgamma(m + 1) - math.lgamma(t + 1) - math.lgamma(m - t + 1)
                          + t * math.log(rho) + (m - t) * math.log1p(-rho))
            counts = {i: c for i, c in parent.counts.items() if i != old_id}
            if t:
                counts[left] = t
            if m - t:
                counts[right] = m - t
            mu, var = parent.mean.copy(), parent.variance.copy()
            mu[ids] += t * child_moments[0][1] + (m - t) * child_moments[1][1] - m * old_mu
            var[ids] += t * child_moments[0][2] + (m - t) * child_moments[1][2] - m * old_var
            var = np.maximum(var, scenario.noise_var)
            candidates.append(State(counts, mu, var, prior, gaussian_score(scenario.y, mu, var, prior)))
    focus = tuple(i for i, c in cells.items() if c.patterns == cell.patterns)
    return cells, candidates, focus, trace, meta['seconds']


def exact_focus_score(scenario, state, cells, focus, order=1):
    """Small-payload reference: integrate one/two uniformly selected focus copies, with Gaussian remainder."""
    model = scenario.model
    if model.b > 10 or order not in (1, 2):
        raise ValueError('Explicit finite reference only')
    occupied = [i for i in focus if state.counts.get(i, 0)]
    total = sum(state.counts[i] for i in occupied)
    if not total:
        return state.score, 0
    order = min(order, total)
    combinations = [(i,) for i in occupied] if order == 1 else itertools.product(occupied, repeat=2)
    terms, work = [], 0
    dictionaries, moments = {}, {}
    for i in occupied:
        c, p = cells[i], cells[i].patterns[0]
        words = [(p << model.b) | v for v in range(1 << model.b) if c.contains(model, (p << model.b) | v)]
        dictionaries[i] = np.stack([model.symbols(word)[1] for word in words])
        moments[i] = c.moments(model)
    positions = model.positions[cells[occupied[0]].patterns[0]]
    for group in combinations:
        chosen = Counter(group)
        if any(count > state.counts[i] for i, count in chosen.items()):
            continue
        weight = state.counts[group[0]] / total
        if order == 2:
            weight *= (state.counts[group[1]] - int(group[1] == group[0])) / (total - 1)
        residual, variance = scenario.y - state.mean, state.variance.copy()
        for i, count in chosen.items():
            indices, mu, var = moments[i]
            residual[indices] += count * mu
            variance[indices] -= count * var
        variance = np.maximum(variance, scenario.noise_var)
        values = dictionaries[group[0]]
        if order == 2:
            values = (values[:, None, :] + dictionaries[group[1]][None, :, :]).reshape(-1, model.code.n)
        base = state.log_prior - .5 * np.sum(np.log(variance) + residual ** 2 / variance)
        local = (values @ (residual[positions] / variance[positions])
                 - .5 * np.sum(values ** 2 / variance[positions], axis=1))
        terms.append(math.log(weight) + base + logsumexp(local) - math.log(len(local)))
        work += len(local)
    return float(logsumexp(terms)), work


def panel(source, out, large=False, widths=(32, 128, 512), order=1, pair_rule='joint'):
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    selected = [r for r in records if r['split'] == 'isolate' and not r['oracle']
                and r['first_truth_loss']['split_kind'] == 'payload']
    sources = [Path(__file__), Path(__file__).with_name('diagnose_cell_beam.py'), ROOT / 'baselines/polar.py',
               ROOT / 'tests/polar_cell_likelihood_test.py']
    design = dict(comparison='Frozen first payload-loss children; uniformly chosen discrete copies on the split pattern.',
        scope='Code-aware local query with diagonal Gaussian outside; not a physical-posterior certificate or receiver.',
        widths=list(widths), discrete_order=order, pair_rule=pair_rule,
        cases=[(r['seed'], r['snr'], r['frame']) for r in selected],
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        inputs_sha256=hashlib.sha256((source / 'frames.jsonl').read_bytes()).hexdigest())
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    (out / 'sources').mkdir()
    for path in sources:
        shutil.copy2(path, out / 'sources' / path.name)
    with (out / 'cuts.jsonl').open('x') as handle:
        for record in selected:
            scenario, labels = load_case(record, large)
            cells, candidates, focus, trace, extraction_seconds = frozen_cut(scenario, record)
            truth = Counter()
            for word in labels:
                matches = [i for i, c in cells.items() if c.contains(scenario.model, word)]
                assert len(matches) == 1
                truth[matches[0]] += 1
            flags = [state.counts == truth for state in candidates]
            assert sum(flags) == 1
            true_index = flags.index(True)
            baseline = np.array([state.score for state in candidates])
            result = dict(seed=record['seed'], snr=record['snr'], frame=record['frame'], trace=trace,
                y_sha256=record['y_sha256'], true_index=true_index, children=len(candidates),
                focus_cells=list(focus), focus_occupancies=[sum(state.counts.get(i, 0) for i in focus) for state in candidates],
                true_counts=sorted(truth.items()),
                gaussian_rank=int(1 + np.count_nonzero(baseline > baseline[true_index] + 1e-9)),
                extraction_seconds=extraction_seconds, arms={})
            for width in widths:
                tick, lower, upper, queries = time.perf_counter(), [], [], []
                for j, state in enumerate(candidates):
                    occupied = [i for i in focus if state.counts.get(i, 0)]
                    total = sum(state.counts[i] for i in occupied)
                    lo, hi = [], []
                    groups = ([(i,) for i in occupied] if order == 1 or total < 2 else
                              [group for group in itertools.combinations_with_replacement(occupied, 2)
                               if group[0] != group[1] or state.counts[group[0]] >= 2])
                    for group in groups:
                        i = group[0]
                        if len(group) == 1:
                            low, high, meta = one_cell_query(scenario, state, cells[i], width)
                            weight = state.counts[i] / total
                        else:
                            other = group[1]
                            low, high, meta = two_cell_query(scenario, state, cells[i], cells[other], width, pair_rule)
                            weight = state.counts[i] * (state.counts[other] - int(i == other)) / (total * (total - 1))
                            if i != other:
                                weight *= 2
                        log_weight = math.log(weight)
                        lo.append(low + log_weight); hi.append(high + log_weight)
                        words = meta.get('words', [w for pair in meta.get('pairs', []) for w in pair])
                        queries.append(dict(child=j, cell=i, cells=list(group),
                            true_words_in_cell=sum(cells[i].contains(scenario.model, w) for w in labels),
                            true_words_in_list=len(set(words) & set(labels)),
                            true_complete_pairs=sum(not (Counter(pair) - Counter(labels)) for pair in meta.get('pairs', [])), **meta))
                    lower.append(float(logsumexp(lo)) if occupied else state.score)
                    upper.append(float(logsumexp(hi)) if occupied else state.score)
                lower, upper = np.array(lower), np.array(upper)
                result['arms'][str(width)] = dict(seconds=time.perf_counter() - tick,
                    lower_rank=int(1 + np.count_nonzero(lower > lower[true_index] + 1e-9)),
                    certified_rank_best=int(1 + np.count_nonzero(lower > upper[true_index] + 1e-9)),
                    certified_rank_worst=int(len(upper) - np.count_nonzero(upper < lower[true_index] - 1e-9)),
                    lower=lower.tolist(), upper=upper.tolist(), queries=queries)
            if not large:
                for reference_order in (1, 2):
                    tick = time.perf_counter()
                    values = [exact_focus_score(scenario, state, cells, focus, reference_order) for state in candidates]
                    scores = np.array([v[0] for v in values])
                    result['arms'][f'exact_{reference_order}'] = dict(seconds=time.perf_counter() - tick,
                        rank=int(1 + np.count_nonzero(scores > scores[true_index] + 1e-9)),
                        scores=scores.tolist(), local_tuple_evaluations=sum(v[1] for v in values))
            handle.write(json.dumps(result, allow_nan=False) + '\n'); handle.flush()
            print({k: result[k] for k in ('seed', 'snr', 'frame', 'children', 'gaussian_rank')},
                  {name: {k: arm[k] for k in ('lower_rank', 'rank', 'certified_rank_best', 'certified_rank_worst', 'seconds') if k in arm}
                   for name, arm in result['arms'].items()}, flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(records=len(selected), status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--widths', type=int, nargs='+', default=[32, 128, 512])
    parser.add_argument('--order', type=int, choices=(1, 2), default=1)
    parser.add_argument('--pair-rule', choices=('joint', 'xor'), default='joint')
    args = parser.parse_args()
    panel(args.source, args.out, args.large, tuple(args.widths), args.order, args.pair_rule)
