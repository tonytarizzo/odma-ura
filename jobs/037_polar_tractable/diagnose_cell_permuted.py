"""Equivalent polar-axis search orders for affine cells; original code, physical scores and source volumes."""

from collections import Counter
import argparse
import hashlib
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
from baselines.polar import append_crc
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_rules, frozen_cut, load_case


def input_plan(code, constraints=(), axes=None):
    """Triangularize the original affine input subspace in a permuted polar-input order."""
    levels = code.n.bit_length() - 1
    axes = tuple(range(levels)) if axes is None else tuple(axes)
    if sorted(axes) != list(range(levels)):
        raise ValueError('Require a permutation of polar coordinate axes')
    permutation = np.array([sum(((i >> k) & 1) << axis for k, axis in enumerate(axes)) for i in range(code.n)])
    affine_rules(code, constraints)
    pivots = {}

    def reduce(key, mask=0, rhs=0):
        while key:
            pivot = key.bit_length() - 1
            if pivot not in pivots:
                break
            row, source, value = pivots[pivot]
            key, mask, rhs = key ^ row, mask ^ source, rhs ^ value
        return key, mask, rhs

    for key, value in constraints:
        row, mask, rhs = reduce(key, rhs=value)
        if row:
            pivots[row.bit_length() - 1] = row, mask, rhs
        elif rhs:
            raise ValueError('Inconsistent affine input constraints')
    transform = append_crc(np.eye(code.payload_bits, dtype=np.uint8), code.crc_bits).T
    rows = [integer(row) for row in transform]
    original = [0] * code.n
    for position, row in zip(code.information, rows):
        original[int(position)] = row
    steps, branches, check_profile = [], 0, []
    for position in permutation:
        row, mask, rhs = reduce(original[position])
        if row:
            pivots[row.bit_length() - 1] = row, mask ^ (1 << branches), rhs
            steps.append((branches, 0, 0))
            branches += 1
        else:
            steps.append((-1, mask, rhs))
        if original[position]:
            check_profile.append(len(check_profile) + 1 - branches)
    if len(pivots) != code.payload_bits:
        raise AssertionError('Polar input map ceased to be injective')
    reconstruction, offset = [], []
    for j in range(code.payload_bits):
        row, mask, rhs = reduce(1 << (code.payload_bits - 1 - j))
        assert not row
        reconstruction.append([(mask >> k) & 1 for k in range(branches)])
        offset.append(rhs)
    forced = [(index, np.array([(mask >> k) & 1 for k in range(branches)], dtype=np.uint8), rhs)
              for index, mask, rhs in steps]
    return dict(permutation=permutation, steps=forced, free_bits=branches,
                reconstruction=np.array(reconstruction, dtype=np.uint8).reshape(code.payload_bits, branches),
                offset=np.array(offset, dtype=np.uint8), axes=axes, check_profile=check_profile)


def subspace_scl(code, llr, plan, width=32):
    llr = np.asarray(llr, dtype=float)
    if llr.shape != (code.n,) or not np.isfinite(llr).all() or not isinstance(width, int) or width < 1:
        raise ValueError('Require finite LLRs and a positive list width')
    stats, discarded = Counter(), []

    def visit(alpha, metrics, history, start):
        length, paths = alpha.shape[1], len(metrics)
        stats['llr_entries'] += alpha.size
        if length == 1:
            index, coefficients, rhs = plan['steps'][start]
            if index >= 0:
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
            chosen = ((history @ coefficients) % 2) ^ rhs
            stats['forced_paths'] += paths
            return chosen[:, None], metrics + np.logaddexp(0., -(1. - 2. * chosen) * alpha[:, 0]), np.arange(paths), history
        half = length // 2
        a, b = alpha[:, :half], alpha[:, half:]
        f = np.logaddexp(0., a + b) - np.logaddexp(a, b)
        left, left_metrics, origins, left_history = visit(f, metrics, history, start)
        a, b = a[origins], b[origins]
        right, final_metrics, right_origins, history = visit(b + (1. - 2. * left) * a, left_metrics, left_history, start + half)
        return np.concatenate((left[right_origins] ^ right, right), axis=1), final_metrics, origins[right_origins], history

    encoded, metrics, _, coordinates = visit(llr[plan['permutation']][None, :], np.zeros(1),
        np.zeros((1, plan['free_bits']), dtype=np.uint8), 0)
    payloads = ((coordinates @ plan['reconstruction'].T) % 2) ^ plan['offset']
    if not np.array_equal(encoded, code.encode(payloads)[:, plan['permutation']]):
        raise AssertionError('Permuted input plan changed the original code')
    order = np.argsort(metrics, kind='stable')
    lower = float(logsumexp(-metrics))
    upper = min(0., float(np.logaddexp(lower, logsumexp(discarded)))) if discarded else lower
    return payloads[order], metrics[order], dict(log_mass_lower=lower, log_mass_upper=upper,
        free_bits=plan['free_bits'], complete=not discarded, work=dict(stats))


def axis_orders(n):
    axes = tuple(range(n.bit_length() - 1))
    return list(dict.fromkeys([axes[k:] + axes[:k] for k in range(len(axes))] + [axes[::-1]]))


def crc_timing_audit(code):
    """Exact dual-check census, exponential in the small CRC length, not the payload alphabet."""
    b, c = code.payload_bits, code.crc_bits
    if not 1 <= c <= 16:
        raise ValueError('This finite census is limited to 1..16 CRC checks')
    r = append_crc(np.eye(b, dtype=np.uint8), c)
    h = np.concatenate((r[:, b:].T, np.eye(c, dtype=np.uint8)), axis=1)
    assert not np.any((h @ r.T) % 2)
    keys = [sum(int(bit) << j for j, bit in enumerate(row)) for row in h]
    current, histogram, best, witness = 0, Counter(), b + c + 1, 0
    for index in range(1, 1 << c):
        current ^= keys[(index & -index).bit_length() - 1]
        weight = current.bit_count()
        histogram[weight] += 1
        if weight < best:
            best, witness = weight, current
    coefficients = ((np.arange(1 << c)[:, None] >> np.arange(c)) & 1).astype(np.uint8)
    dense = ((coefficients @ h) % 2).sum(axis=1)
    assert Counter(map(int, dense[1:])) == histogram
    return dict(payload_bits=b, crc_bits=c, unfrozen_length=b + c, nonzero_checks=(1 << c) - 1,
                minimum_check_weight=best, minimum_check_support=[j for j in range(b + c) if witness >> j & 1],
                weight_histogram=dict(sorted(histogram.items())))


def panel(source, lists, out, large=False, width=32):
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    cuts = [json.loads(line) for line in (lists / 'cuts.jsonl').read_text().splitlines()]
    baseline_width = '512' if large else '128'
    files = [Path(__file__), Path(__file__).with_name('diagnose_cell_likelihood.py'),
             ROOT / 'tests/polar_cell_permuted_test.py', ROOT / 'baselines/polar.py']
    design = dict(stage='Exploratory frozen one-copy query; cyclic coordinate-axis orders and reversal.',
        baseline_width=int(baseline_width), width_per_order=width, no_truth_in_proposal=True,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        inputs_sha256=hashlib.sha256((lists / 'cuts.jsonl').read_bytes()).hexdigest())
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    (out / 'sources').mkdir()
    for file in files:
        shutil.copy2(file, out / 'sources' / file.name)
    with (out / 'cuts.jsonl').open('x') as handle:
        for cut in cuts:
            record = next(r for r in records if (r['seed'], r['snr'], r['frame']) == (cut['seed'], cut['snr'], cut['frame'])
                          and r['split'] == 'isolate' and not r['oracle'])
            scenario, labels = load_case(record, large)
            cells, states, focus, trace, extraction = frozen_cut(scenario, record)
            assert trace == cut['trace'] and len(states) == cut['children']
            model, plans, costs = scenario.model, {}, Counter()
            result = dict(seed=cut['seed'], snr=cut['snr'], frame=cut['frame'], true_index=cut['true_index'],
                          children=len(states), y_sha256=cut['y_sha256'], extraction_seconds=extraction, queries=[], arms={}, plans={})
            accumulated = {arm: [[] for _ in states] for arm in ('baseline', 'permuted', 'union')}
            tick_all = time.perf_counter()
            for query in cut['arms'][baseline_width]['queries']:
                tick = time.perf_counter()
                j, i = query['child'], query['cell']
                state, cell = states[j], cells[i]
                p = cell.patterns[0]
                positions, amplitudes = model.positions[p], model.amplitudes[p]
                indices, mu, var = cell.moments(model)
                residual, variance = scenario.y - state.mean, state.variance.copy()
                residual[indices] += mu
                variance[indices] -= var
                variance = np.maximum(variance, scenario.noise_var)
                llr = 2 * amplitudes * residual[positions] / variance[positions]
                costs['query_setup_seconds'] += time.perf_counter() - tick
                if i not in plans:
                    tick = time.perf_counter()
                    plans[i] = [input_plan(model.code, cell.path, axes) for axes in axis_orders(model.code.n)]
                    costs['plan_build_seconds'] += time.perf_counter() - tick
                    costs['plans_built'] += len(plans[i])
                    result['plans'][i] = [dict(axes=list(plan['axes']), free_bits=plan['free_bits'],
                                               check_profile=plan['check_profile']) for plan in plans[i]]
                found, orders, upper = set(), [], query['log_mass_upper']
                for plan in plans[i]:
                    tick = time.perf_counter()
                    payloads, _, meta = subspace_scl(model.code, llr, plan, width)
                    costs['proposal_seconds'] += time.perf_counter() - tick
                    costs['scl_calls'] += 1
                    costs['llr_entries'] += meta['work']['llr_entries']
                    ids = [model.word(p, v) for v in payloads]
                    found.update(ids)
                    upper = min(upper, meta['log_mass_upper'])
                    orders.append(dict(axes=list(plan['axes']), words=ids, **meta))
                baseline = set(query['words'])
                pools = dict(baseline=baseline, permuted=found, union=baseline | found)
                true_cell = {w for w in labels if cell.contains(model, w)}
                row = dict(child=j, cell=i, true_words_in_cell=len(true_cell), orders=orders, pools={}, log_mass_upper=upper)
                total = sum(state.counts.get(k, 0) for k in focus)
                for arm, pool in pools.items():
                    tick = time.perf_counter()
                    ids = sorted(pool)
                    assert all(cell.contains(model, word) for word in ids)
                    payloads = np.array([bits(model.split(word)[1], model.b) for word in ids])
                    signs = 1 - 2 * model.code.encode(payloads).astype(int)
                    leaf = -np.logaddexp(0., -signs * llr).sum(1)
                    mass = float(logsumexp(leaf))
                    assert mass <= upper + 1e-8
                    accumulated[arm][j].append(math.log(state.counts[i] / total) + query['log_normalizer'] + mass)
                    row['pools'][arm] = dict(words=ids, true_words=sorted(set(ids) & true_cell), log_mass=mass,
                                            best_log_leaf=float(leaf.max()))
                    costs[arm + '_rescore_seconds'] += time.perf_counter() - tick
                    costs[arm + '_encoded_words'] += len(ids)
                result['queries'].append(row)
            for arm, terms in accumulated.items():
                scores = np.array([float(logsumexp(values)) if values else states[j].score for j, values in enumerate(terms)])
                result['arms'][arm] = dict(scores=scores.tolist(), rank=int(1 + np.count_nonzero(scores > scores[cut['true_index']] + 1e-9)))
            costs['total_pass_seconds'] = time.perf_counter() - tick_all
            result['costs'] = dict(costs)
            result['baseline_discovery_reused'] = True
            handle.write(json.dumps(result, allow_nan=False) + '\n'); handle.flush()
            print({k: result[k] for k in ('seed', 'snr', 'frame')}, 'ranks', {a: v['rank'] for a, v in result['arms'].items()},
                  'true word query hits', {a:sum(len(q['pools'][a]['true_words']) for q in result['queries']) for a in accumulated},
                  'costs', dict(costs), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(records=len(cuts), status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--lists', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--width', type=int, default=32)
    args = parser.parse_args()
    panel(args.source, args.lists, args.out, args.large, args.width)
