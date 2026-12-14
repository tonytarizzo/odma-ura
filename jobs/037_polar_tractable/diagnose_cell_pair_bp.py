"""Four-state code-graph messages for frozen same-pattern pair queries; physical scoring stays separate."""

from collections import Counter
from dataclasses import dataclass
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
from framework.polar_tractable import bits, integer
from diagnose_cell_bp import project_payload
from diagnose_cell_likelihood import affine_pair_scl, affine_rules, frozen_cut, load_case
from diagnose_joint_prefix import polar_lp_graph

XOR = np.arange(4)[:, None] ^ np.arange(4)[None, :]


def paired_affine_moments(code, amplitudes, equations=()):
    """Exact mean/diagonal variance of an ordered same-pattern pair in a joint affine subspace.

    The first payload occupies the high b bits, the second the low b bits. This permits cross-user
    parity equations; it is a local algebra operation, not yet a grouped decoder state.
    """
    amplitudes = np.asarray(amplitudes, dtype=float)
    if amplitudes.shape != (code.n,) or not np.isfinite(amplitudes).all():
        raise ValueError('Require finite per-symbol amplitudes')
    b, pivots = code.payload_bits, {}
    for key, rhs in equations:
        if not 0 <= key < 1 << (2 * b) or rhs not in (0, 1):
            raise ValueError('Invalid joint affine equation')
        while key:
            p = key.bit_length() - 1
            if p not in pivots:
                pivots[p] = key, rhs; break
            row, value = pivots[p]; key, rhs = key ^ row, rhs ^ value
        if not key and rhs:
            raise ValueError('Empty joint affine cell')
    keys = [integer(row) for row in code.encode(np.eye(b, dtype=np.uint8)).T]
    reduced, signs = [], []
    for shift in (b, 0):
        user_keys, user_signs = [], []
        for original in keys:
            key, phase = original << shift, 0
            for pivot in sorted(pivots, reverse=True):
                if key >> pivot & 1:
                    row, value = pivots[pivot]; key, phase = key ^ row, phase ^ value
            user_keys.append(key); user_signs.append(1 - 2 * phase)
        reduced.append(user_keys); signs.append(np.array(user_signs))
    mean = amplitudes * sum(sign * np.array([key == 0 for key in user]) for user, sign in zip(reduced, signs))
    same = np.array([a == b for a, b in zip(*reduced)])
    second = amplitudes ** 2 * (2 + 2 * signs[0] * signs[1] * same)
    return mean, second - mean ** 2, dict(free_bits=2 * b - len(pivots), rank=len(pivots))


def normalize(values):
    return values - logsumexp(values, axis=-1, keepdims=True)


def xor_convolution(first, second):
    return (first[..., XOR] * second[..., None, :]).sum(axis=-1)


def factor_messages(incoming, masks, rhs, cap=30.):
    """Exact local XOR/masked-XOR update, followed by declared finite log-message saturation."""
    probabilities = np.exp(normalize(incoming))
    groups, degree, _ = probabilities.shape
    prefix = np.zeros((groups, degree + 1, 4)); suffix = prefix.copy()
    prefix[:, 0, 0] = suffix[:, degree, 0] = 1.
    for j in range(degree):
        prefix[:, j + 1] = xor_convolution(prefix[:, j], probabilities[:, j])
    for j in reversed(range(degree)):
        suffix[:, j] = xor_convolution(suffix[:, j + 1], probabilities[:, j])
    others = xor_convolution(prefix[:, :-1], suffix[:, 1:])
    allowed = (XOR[None] & masks[:, None, None]) == rhs[:, None, None]
    proposed = np.einsum('gdt,gst->gds', others, allowed)
    proposed /= proposed.max(axis=-1, keepdims=True)
    return normalize(np.log(np.maximum(proposed, np.exp(-cap))))


@dataclass
class PairGraph:
    variables: int
    groups: tuple

    @classmethod
    def build(cls, variables, checks):
        grouped = {}
        for nodes, mask, rhs in checks:
            nodes = tuple(nodes)
            if (not nodes or len(nodes) != len(set(nodes)) or min(nodes) < 0 or max(nodes) >= variables
                    or mask not in (1, 2, 3) or rhs < 0 or rhs & mask != rhs):
                raise ValueError('Invalid four-state parity factor')
            grouped.setdefault(len(nodes), []).append((nodes, mask, rhs))
        groups = tuple((np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
                       for _, rows in sorted(grouped.items()))
        return cls(variables, groups)

    @property
    def edges(self):
        return sum(nodes.size for nodes, _, _ in self.groups)

    def violations(self, values):
        return sum(int(np.count_nonzero((np.bitwise_xor.reduce(values[nodes], axis=1) & mask) != rhs))
                   for nodes, mask, rhs in self.groups)


def pair_graph(code, constraints):
    if len(constraints) != 2:
        raise ValueError('Require two affine cells')
    matrix, _, symbols, operations = polar_lp_graph(code)
    checks = [(nodes, 3, 0) for nodes in operations]
    shared = {}
    for user, path in enumerate(constraints):
        affine_rules(code, path)
        bit = 1 << (1 - user)
        for key, value in path:
            if not key:
                continue
            mask, rhs = shared.get(key, (0, 0))
            if mask & bit and (rhs & bit) != bit * value:
                raise ValueError('Conflicting duplicated equation')
            shared[key] = mask | bit, (rhs & ~bit) | (value * bit)
    for key, (mask, rhs) in shared.items():
        nodes = tuple(j for j in range(code.payload_bits) if key >> (code.payload_bits - 1 - j) & 1)
        checks.append((nodes, mask, rhs))
    return PairGraph.build(matrix.shape[1], checks), symbols, operations


def pair_bp(graph, prior, *, iterations=50, checkpoints=(5, 20, 50), damping=.5, cap=30.):
    prior = np.asarray(prior, dtype=float)
    if (prior.shape != (graph.variables, 4) or not np.isfinite(prior).all() or iterations < 1
            or any(t < 1 or t > iterations for t in checkpoints) or not 0 < damping <= 1 or not 0 < cap <= 30):
        raise ValueError('Invalid finite four-state BP inputs')
    messages = [np.full((*nodes.shape, 4), -math.log(4)) for nodes, _, _ in graph.groups]

    def totals():
        values = prior.copy()
        for (nodes, _, _), message in zip(graph.groups, messages):
            np.add.at(values, nodes.ravel(), message.reshape(-1, 4))
        return values

    snapshots = {}
    for step in range(1, iterations + 1):
        total = totals()
        change = 0.
        for j, (nodes, mask, rhs) in enumerate(graph.groups):
            proposed = factor_messages(total[nodes] - messages[j], mask, rhs, cap)
            updated = normalize((1 - damping) * messages[j] + damping * proposed)
            change = max(change, float(np.max(np.abs(updated - messages[j]))))
            messages[j] = updated
        if step in checkpoints:
            belief = normalize(totals())
            snapshots[step] = dict(log_belief=belief, violations=graph.violations(np.argmax(belief, axis=1)),
                                   max_log_message_change=change)
    return snapshots, dict(iterations=iterations, factor_edge_updates=iterations * graph.edges,
                           scalar_edge_entries=4 * iterations * graph.edges, damping=damping, cap=cap,
                           exact_on_loopy_graph=False)


def guided_pairs(code, channels, constraints, *, width=128, iterations=50, checkpoints=(5, 20, 50), graph_data=None):
    tick = time.perf_counter()
    graph, symbols, _ = pair_graph(code, constraints) if graph_data is None else graph_data
    graph_seconds = time.perf_counter() - tick
    prior = np.zeros((graph.variables, 4)); active = symbols >= 0
    np.add.at(prior, symbols[active], channels[active])
    tick = time.perf_counter()
    snapshots, stats = pair_bp(graph, prior, iterations=iterations, checkpoints=checkpoints)
    bp_seconds = time.perf_counter() - tick
    unique, rows, work = {}, [], Counter()
    for step, snapshot in snapshots.items():
        tick = time.perf_counter()
        belief = snapshot['log_belief']
        guide = np.asarray(channels).copy(); guide[active] = belief[symbols[active]]
        pairs, _, meta = affine_pair_scl(code, guide, constraints, width)
        work.update(meta['work'])
        for pair in pairs:
            unique[tuple(map(integer, pair))] = pair
        marginals = belief[:code.payload_bits].reshape(-1, 2, 2)
        projected = np.stack([project_payload(code, np.argmax(logsumexp(marginals, axis=2 - user), axis=1), constraints[user])
                              for user in range(2)])
        unique[tuple(map(integer, projected))] = projected
        rows.append(dict(step=step, violations=snapshot['violations'], max_log_message_change=snapshot['max_log_message_change'],
                         projected_pair=list(map(integer, projected)), list_count=len(pairs), seconds=time.perf_counter() - tick))
    return np.array(list(unique.values())), dict(graph_seconds=graph_seconds, bp_seconds=bp_seconds,
             bp=stats, checkpoints=rows, list_work=dict(work), candidate_count=len(unique), physical_mass_from_beliefs=False)


def panel(source, lists, out, *, large=False, iterations=50, wide=512, reuse_wide=False):
    out.mkdir(parents=True, exist_ok=False)
    cuts = [json.loads(s) for s in (lists / 'cuts.jsonl').read_text().splitlines()]
    records = [json.loads(s) for s in (source / 'frames.jsonl').read_text().splitlines()]
    checkpoints = (5, 20, 50) if iterations == 50 else (50, 100, 200)
    if iterations not in (50, 200):
        raise ValueError('Use a declared 50- or 200-iteration schedule')
    files = [Path(__file__), Path(__file__).with_name('diagnose_cell_bp.py'),
             Path(__file__).with_name('diagnose_cell_likelihood.py'), Path(__file__).with_name('diagnose_joint_prefix.py'),
             ROOT / 'tests/polar_cell_pair_bp_test.py']
    design = dict(scope='Frozen supplied-cell pair queries, Gaussian outside; not a complete receiver',
                  baseline_width=128, guided_width=128, wide_width=wide, iterations=iterations,
                  checkpoints=checkpoints, no_truth_in_proposal=True, reuse_wide=reuse_wide,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  inputs_sha256=hashlib.sha256((lists / 'cuts.jsonl').read_bytes()).hexdigest())
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n'); (out / 'sources').mkdir()
    for file in files:
        shutil.copy2(file, out / 'sources' / file.name)
    with (out / 'cuts.jsonl').open('x') as handle:
        for cut in cuts:
            wide_queries = {(q['child'], tuple(q['cells'])): q for q in cut['arms'][str(wide)]['queries']} if reuse_wide else {}
            record = next(r for r in records if (r['seed'], r['snr'], r['frame']) == (cut['seed'], cut['snr'], cut['frame'])
                          and r['split'] == 'isolate' and not r['oracle'])
            scenario, truth = load_case(record, large)
            cells, states, focus, trace, extraction = frozen_cut(scenario, record)
            assert trace == cut['trace'] and hashlib.sha256(scenario.y.tobytes()).hexdigest() == cut['y_sha256']
            model = scenario.model
            terms = {arm: [[] for _ in states] for arm in ('baseline', 'bp_union', 'wide_union')}
            result = dict(seed=cut['seed'], snr=cut['snr'], frame=cut['frame'], true_index=cut['true_index'],
                          children=len(states), y_sha256=cut['y_sha256'], extraction_seconds=extraction, queries=[], arms={})
            costs, cache = Counter(), {}; start_all = time.perf_counter()
            for query in cut['arms']['128']['queries']:
                j, group = query['child'], query['cells']; state = states[j]
                total = sum(state.counts.get(i, 0) for i in focus)
                if len(group) == 1:
                    weight = state.counts[group[0]] / total
                    for arm in terms:
                        terms[arm][j].append(math.log(weight) + query['log_normalizer'] + query['log_mass_lower'])
                    result['queries'].append(dict(child=j, cells=group, reused_one_copy=True)); continue
                tick = time.perf_counter()
                selected = [cells[i] for i in group]; p = selected[0].patterns[0]
                assert selected[0].patterns == selected[1].patterns == (p,)
                residual, variance = scenario.y - state.mean, state.variance.copy()
                for cell in selected:
                    indices, mu, var = cell.moments(model); residual[indices] += mu; variance[indices] -= var
                if np.min(variance) < scenario.noise_var * (1 - 1e-9):
                    raise AssertionError('Pair removal fell below physical noise')
                variance = np.maximum(variance, scenario.noise_var)
                positions, amplitudes = model.positions[p], model.amplitudes[p]; sums = np.array([2., 0., 0., -2.])
                channels = (amplitudes[:, None] * residual[positions, None] * sums
                            - .5 * amplitudes[:, None] ** 2 * sums ** 2) / variance[positions, None]
                constraints = tuple(c.path for c in selected); key = tuple(group)
                costs['context_seconds'] += time.perf_counter() - tick
                if key not in cache:
                    tick = time.perf_counter(); cache[key] = pair_graph(model.code, constraints)
                    costs['graph_seconds'] += time.perf_counter() - tick
                tick = time.perf_counter()
                proposed, meta = guided_pairs(model.code, channels, constraints, iterations=iterations,
                                              checkpoints=checkpoints, graph_data=cache[key])
                costs['guided_seconds'] += time.perf_counter() - tick
                costs['bp_scalar_edge_entries'] += meta['bp']['scalar_edge_entries']
                tick = time.perf_counter()
                if reuse_wide:
                    reference = wide_queries[(j, key)]
                    wider = np.array([[bits(model.split(w)[1], model.b) for w in pair] for pair in reference['pairs']])
                    wide_meta = dict(work=reference['work'])
                else:
                    wider, _, wide_meta = affine_pair_scl(model.code, channels, constraints, wide)
                costs['wide_seconds'] += time.perf_counter() - tick
                baseline = {tuple(pair) for pair in query['pairs']}
                pools = dict(baseline=baseline, bp_union=baseline | {tuple(model.word(p, v) for v in pair) for pair in proposed},
                             wide_union=baseline | {tuple(model.word(p, v) for v in pair) for pair in wider})
                weight = state.counts[group[0]] * (state.counts[group[1]] - int(group[0] == group[1])) / (total * (total - 1))
                weight *= 1 if group[0] == group[1] else 2
                row = dict(child=j, cells=group, guided=meta, wide_work=wide_meta['work'], wide_reused=reuse_wide, pools={})
                channel = normalize(channels)
                for arm, pool in pools.items():
                    tick = time.perf_counter(); pairs = sorted(pool)
                    for pair in pairs:
                        if not all(cell.contains(model, word) for cell, word in zip(selected, pair)):
                            raise AssertionError('Pair proposal left its affine cells')
                    payloads = np.array([[bits(model.split(w)[1], model.b) for w in pair] for pair in pairs])
                    encoded = model.code.encode(payloads); values = (encoded[:, 0] << 1) | encoded[:, 1]
                    leaf = channel[np.arange(model.code.n)[None, :], values].sum(1)
                    mass = float(logsumexp(leaf))
                    if mass > query['log_mass_upper'] + 1e-8:
                        raise AssertionError('Physical union exceeds original prefix bound')
                    true_pairs = [pair for pair in pairs if not (Counter(pair) - Counter(truth))]
                    row['pools'][arm] = dict(pairs=pairs, log_mass=mass, best_log_leaf=float(leaf.max()),
                         true_pairs=true_pairs, true_words=sorted(set(w for pair in pairs for w in pair) & set(truth)))
                    terms[arm][j].append(math.log(weight) + query['log_normalizer'] + mass)
                    costs[arm + '_scoring_seconds'] += time.perf_counter() - tick
                    costs[arm + '_encoded_pairs'] += len(pairs)
                result['queries'].append(row)
                print('query', j, group, 'true pairs', {a: len(v['true_pairs']) for a, v in row['pools'].items()}, flush=True)
            for arm, values in terms.items():
                scores = [float(logsumexp(v)) if v else states[j].score for j, v in enumerate(values)]
                result['arms'][arm] = dict(scores=scores, rank=1 + sum(v > scores[cut['true_index']] + 1e-9 for v in scores))
            result['costs'] = dict(costs, total_pass_seconds=time.perf_counter() - start_all,
                                   baseline_discovery_reused=True, wide_discovery_reused=reuse_wide)
            handle.write(json.dumps(result, allow_nan=False) + '\n'); handle.flush()
            print('cut', cut['seed'], cut['snr'], cut['frame'], {a: v['rank'] for a, v in result['arms'].items()}, flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(records=len(cuts), status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--lists', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--iterations', type=int, default=50)
    parser.add_argument('--wide', type=int, default=512)
    parser.add_argument('--reuse-wide', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.lists, args.out, large=args.large, iterations=args.iterations, wide=args.wide, reuse_wide=args.reuse_wide)
