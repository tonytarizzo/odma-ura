"""Whole-constraint message guidance for frozen affine-cell queries; physical leaf scores remain unchanged."""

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
from baselines.polar import append_crc
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_rules, affine_scl, frozen_cut, load_case
from diagnose_joint_prefix import polar_lp_graph


@dataclass
class ParityGraph:
    variables: int
    groups: tuple

    @classmethod
    def build(cls, variables, checks, rhs):
        by_degree = {}
        for nodes, value in zip(checks, rhs):
            nodes = tuple(nodes)
            if len(nodes) != len(set(nodes)) or not nodes or min(nodes) < 0 or max(nodes) >= variables or value not in (0, 1):
                raise ValueError('Require nonempty, distinct-variable binary parity checks')
            by_degree.setdefault(len(nodes), []).append((nodes, value))
        groups = tuple((np.array([row for row, _ in values], dtype=int), np.array([rhs for _, rhs in values], dtype=int))
                       for _, values in sorted(by_degree.items()))
        return cls(variables, groups)

    @property
    def edges(self):
        return sum(nodes.size for nodes, _ in self.groups)

    def violations(self, values):
        return sum(int(np.count_nonzero(np.sum(values[nodes], axis=1) % 2 != rhs)) for nodes, rhs in self.groups)


def polar_graph(code, constraints=(), variant='native'):
    if variant == 'native':
        matrix, _, symbols, operations = polar_lp_graph(code)
        variables = matrix.shape[1]
    elif variant == 'balanced_reverse':
        variables, operations = code.payload_bits, []

        def xor_node(left, right):
            nonlocal variables
            if left == -1:
                return right
            if right == -1:
                return left
            if left == right:
                return -1
            output = variables
            variables += 1
            operations.append((left, right, output))
            return output

        crc = append_crc(np.eye(code.payload_bits, dtype=np.uint8), code.crc_bits)[:, code.payload_bits:]
        data = list(range(code.payload_bits))
        for column in crc.T:
            nodes = list(map(int, np.flatnonzero(column)))
            while len(nodes) > 1:
                nodes = [xor_node(nodes[j], nodes[j + 1]) for j in range(0, len(nodes) - 1, 2)] + nodes[len(nodes) // 2 * 2:]
            data.append(nodes[0] if nodes else -1)
        symbols = np.full(code.n, -1, dtype=int)
        symbols[code.information] = data
        for level in reversed(range(code.n.bit_length() - 1)):
            width = 1 << level
            for start in range(0, code.n, 2 * width):
                for offset in range(width):
                    i, j = start + offset, start + offset + width
                    symbols[i] = xor_node(int(symbols[i]), int(symbols[j]))
    else:
        raise ValueError('Unknown exact polar/CRC graph representation')
    checks, rhs = list(operations), [0] * len(operations)
    affine_rules(code, constraints)
    for key, value in constraints:
        if not key:
            continue
        checks.append(tuple(j for j in range(code.payload_bits) if key >> (code.payload_bits - 1 - j) & 1))
        rhs.append(value)
    return ParityGraph.build(variables, checks, rhs), symbols, operations


def check_messages(incoming, rhs, cap=30.):
    """Exact parity sum-product update, with an explicit finite message-saturation approximation."""
    values = np.tanh(np.clip(incoming, -cap, cap) / 2)
    prefix = np.concatenate((np.ones((len(values), 1)), np.cumprod(values[:, :-1], axis=1)), axis=1)
    suffix = np.concatenate((np.cumprod(values[:, :0:-1], axis=1)[:, ::-1], np.ones((len(values), 1))), axis=1)
    product = prefix * suffix * (1 - 2 * rhs[:, None])
    limit = np.tanh(cap / 2)
    return 2 * np.arctanh(np.clip(product, -limit, limit))


def belief_propagation(graph, prior, iterations=50, damping=.5, cap=30., checkpoints=(5, 20, 50)):
    prior = np.asarray(prior, dtype=float)
    if (prior.shape != (graph.variables,) or not np.isfinite(prior).all() or iterations < 1
            or not 0 < damping <= 1 or not 0 < cap <= 30 or any(t < 1 or t > iterations for t in checkpoints)):
        raise ValueError('Invalid finite BP inputs or numerical controls')
    messages = [np.zeros_like(nodes, dtype=float) for nodes, _ in graph.groups]
    snapshots = {}
    for step in range(1, iterations + 1):
        total = prior.copy()
        for (nodes, _), message in zip(graph.groups, messages):
            total += np.bincount(nodes.ravel(), weights=message.ravel(), minlength=graph.variables)
        maximum_change = 0.
        for j, (nodes, rhs) in enumerate(graph.groups):
            proposed = check_messages(total[nodes] - messages[j], rhs, cap)
            updated = (1 - damping) * messages[j] + damping * proposed
            maximum_change = max(maximum_change, float(np.max(np.abs(updated - messages[j]))))
            messages[j] = updated
        if step in checkpoints:
            posterior = prior.copy()
            for (nodes, _), message in zip(graph.groups, messages):
                posterior += np.bincount(nodes.ravel(), weights=message.ravel(), minlength=graph.variables)
            snapshots[step] = dict(llr=posterior, violations=graph.violations((posterior < 0).astype(int)),
                                   maximum_message_change=maximum_change)
    return snapshots, dict(iterations=iterations, edge_message_updates=iterations * graph.edges,
                           damping=damping, message_cap=cap, exact_on_loopy_graph=False)


def project_payload(code, payload, constraints):
    """Set dependent affine inputs from the proposed free payload bits, then ordinary encoding supplies the CRC."""
    payload = np.asarray(payload, dtype=np.uint8).copy()
    _, _, forced, _ = affine_rules(code, constraints)
    for index in sorted(forced):
        coefficients, rhs = forced[index]
        payload[index] = int(payload @ coefficients) % 2 ^ rhs
    return payload


def guided_words(code, llr, constraints, graph_data, width=128, iterations=50, damping=.5, cap=30., checkpoints=(5, 20, 50),
                 list_provider=affine_scl):
    graph, symbols, _ = graph_data
    prior = np.zeros(graph.variables)
    active = symbols >= 0
    np.add.at(prior, symbols[active], llr[active])
    tick = time.perf_counter()
    snapshots, stats = belief_propagation(graph, prior, iterations, damping, cap, checkpoints)
    words, rows, scl_work = {}, [], Counter()
    for step, snapshot in snapshots.items():
        posterior = snapshot['llr']
        projected = project_payload(code, (posterior[:code.payload_bits] < 0).astype(np.uint8), constraints)
        words[integer(projected)] = projected
        guide = np.asarray(llr).copy()
        guide[active] = posterior[symbols[active]]
        payloads, _, meta = list_provider(code, guide, constraints, width)
        scl_work.update(meta['work'])
        for payload in payloads:
            words[integer(payload)] = payload
        rows.append(dict(step=step, violations=snapshot['violations'], maximum_message_change=snapshot['maximum_message_change'],
                         projected_word=integer(projected), list_words=[integer(v) for v in payloads]))
    return np.array(list(words.values()), dtype=np.uint8), dict(seconds=time.perf_counter() - tick,
        bp=stats, scl_work=dict(scl_work), checkpoints=rows, candidate_count=len(words),
        proposal_only=True, physical_mass_from_modified_llrs=False)


def panel(source, lists, out, large=False, wide=2048, iterations=50, graph_variant='native'):
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    cuts = [json.loads(line) for line in (lists / 'cuts.jsonl').read_text().splitlines()]
    baseline_width = '512' if large else '128'
    checkpoints = (5, 20, 50) if iterations == 50 else (50, 100, 200)
    if iterations not in (50, 200):
        raise ValueError('This diagnostic declares either the initial or the long-iteration schedule')
    files = [Path(__file__), Path(__file__).with_name('diagnose_cell_likelihood.py'),
             Path(__file__).with_name('diagnose_joint_prefix.py'), ROOT / 'tests/polar_cell_bp_test.py']
    design = dict(stage='Frozen one-copy contexts; whole-constraint BP is proposal guidance only.',
        baseline_width=int(baseline_width), wide_control=wide, bp_iterations=iterations, damping=.5, message_cap=30.,
        checkpoints=list(checkpoints), graph_variant=graph_variant, guided_scl_width=128, no_truth_in_proposal=True,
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
            model, graphs = scenario.model, {}
            result = dict(seed=cut['seed'], snr=cut['snr'], frame=cut['frame'], true_index=cut['true_index'],
                          children=len(states), y_sha256=cut['y_sha256'], extraction_seconds=extraction, queries=[], arms={})
            accumulated = {arm: [[] for _ in states] for arm in ('baseline', 'bp_union', 'wide_union')}
            costs = Counter()
            pass_tick = time.perf_counter()
            for query in cut['arms'][baseline_width]['queries']:
                tick = time.perf_counter()
                j, i = query['child'], query['cell']
                state, cell = states[j], cells[i]
                p, positions, amplitudes = cell.patterns[0], model.positions[cell.patterns[0]], model.amplitudes[cell.patterns[0]]
                indices, mu, var = cell.moments(model)
                residual, variance = scenario.y - state.mean, state.variance.copy()
                residual[indices] += mu
                variance[indices] -= var
                variance = np.maximum(variance, scenario.noise_var)
                llr = 2 * amplitudes * residual[positions] / variance[positions]
                costs['query_setup_seconds'] += time.perf_counter() - tick
                if i not in graphs:
                    tick = time.perf_counter()
                    graphs[i] = polar_graph(model.code, cell.path, graph_variant)
                    costs['graph_build_seconds'] += time.perf_counter() - tick
                payloads, guided_meta = guided_words(model.code, llr, cell.path, graphs[i], iterations=iterations, checkpoints=checkpoints)
                costs['bp_query_seconds'] += guided_meta['seconds']
                costs['bp_edge_updates'] += guided_meta['bp']['edge_message_updates']
                tick = time.perf_counter()
                wide_payloads, _, wide_meta = affine_scl(model.code, llr, cell.path, wide)
                costs['wide_query_seconds'] += time.perf_counter() - tick
                baseline = set(query['words'])
                pools = dict(baseline=baseline, bp_union=baseline | {model.word(p, v) for v in payloads},
                             wide_union=baseline | {model.word(p, v) for v in wide_payloads})
                true_cell = {w for w in labels if cell.contains(model, w)}
                row = dict(child=j, cell=i, true_words_in_cell=len(true_cell), bp=guided_meta, wide_work=wide_meta['work'], pools={})
                total = sum(state.counts.get(k, 0) for k in focus)
                for arm, pool in pools.items():
                    tick = time.perf_counter()
                    ids = sorted(pool)
                    if not all(cell.contains(model, word) for word in ids):
                        raise AssertionError('Proposer left the requested affine cell')
                    values = np.array([bits(model.split(word)[1], model.b) for word in ids])
                    signs = 1 - 2 * model.code.encode(values).astype(int)
                    leaf = -np.logaddexp(0., -signs * llr).sum(1)
                    mass = float(logsumexp(leaf))
                    if mass > query['log_mass_upper'] + 1e-8:
                        raise AssertionError('Original discarded-prefix bound failed to cover union')
                    value = query['log_normalizer'] + mass
                    accumulated[arm][j].append(math.log(state.counts[i] / total) + value)
                    row['pools'][arm] = dict(words=ids, true_words=sorted(set(ids) & true_cell), log_mass=mass,
                                            best_log_leaf=float(leaf.max()))
                    costs[arm + '_rescore_seconds'] += time.perf_counter() - tick
                    costs[arm + '_encoded_words'] += len(ids)
                    costs[arm + '_encoded_symbols'] += len(ids) * model.code.n
                result['queries'].append(row)
            for arm, terms in accumulated.items():
                scores = np.array([float(logsumexp(values)) if values else states[j].score for j, values in enumerate(terms)])
                result['arms'][arm] = dict(scores=scores.tolist(), rank=int(1 + np.count_nonzero(scores > scores[cut['true_index']] + 1e-9)))
            result['costs'] = dict(costs)
            result['costs']['total_pass_seconds'] = time.perf_counter() - pass_tick
            result['costs']['baseline_discovery_reused'] = True
            handle.write(json.dumps(result, allow_nan=False) + '\n'); handle.flush()
            hits = {arm: sum(len(q['pools'][arm]['true_words']) for q in result['queries']) for arm in accumulated}
            print({k: result[k] for k in ('seed', 'snr', 'frame')}, 'ranks', {a: v['rank'] for a, v in result['arms'].items()},
                  'true word query hits', hits, 'costs', dict(costs), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(records=len(cuts), status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--lists', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--wide', type=int, default=2048)
    parser.add_argument('--iterations', type=int, choices=(50, 200), default=50)
    parser.add_argument('--graph-variant', choices=('native', 'balanced_reverse'), default='native')
    args = parser.parse_args()
    panel(args.source, args.lists, args.out, args.large, args.wide, args.iterations, args.graph_variant)
