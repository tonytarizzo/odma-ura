"""Adaptive parity-basis proposals with exact mixture densities for weighted affine-group queries."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import expit, logsumexp

from diagnose_pair_activation import ROOT
from diagnose_pair_soft_groups import block_log_evidence, contract, linear_coordinates
from diagnose_cell_bp import ParityGraph, belief_propagation


def systematic(keys, reliability):
    order = sorted(range(len(keys)), key=lambda j: (-abs(reliability[j]), keys[j]))
    chosen, representations, relations = linear_coordinates([keys[j] for j in order])
    basis = [order[j] for j in chosen]
    matrix = np.zeros((len(keys), len(basis)), dtype=np.uint8)
    for i, mask in zip(order, representations):
        matrix[i] = [(mask >> j) & 1 for j in range(len(basis))]
    checks = [[order[j] for j in range(len(order)) if mask & (1 << j)] for mask in relations]
    return basis, matrix, ParityGraph.build(len(keys), checks, [0] * len(checks))


def build_guides(keys, fields, mode, rounds=10, inner=5, proposal_cap=12.):
    if mode not in ('basis', 'static', 'adaptive') or rounds < 1 or inner < 1 or not 0 < proposal_cap <= 30:
        raise ValueError('Invalid declared guide controls')
    fields = np.asarray(fields, dtype=float)
    if len(keys) != len(fields) or not np.isfinite(fields).all() or any(key <= 0 for key in keys):
        raise ValueError('Require finite nonconstant character factors')
    started = time.perf_counter()
    prior = 2 * fields
    basis, matrix, graph = systematic(keys, prior)
    proposals = [dict(basis=basis, matrix=matrix, llr=np.clip(prior[basis], -proposal_cap, proposal_cap))]
    work = Counter(basis_builds=1, elimination_input_rows=len(keys))
    trace = []
    if mode == 'static':
        steps = tuple(inner * j for j in range(1, rounds + 1))
        snapshots, meta = belief_propagation(graph, prior, rounds * inner, .5, 30., steps)
        work['bp_edge_updates'] += meta['edge_message_updates']
        for step in steps:
            posterior = snapshots[step]['llr']
            proposals.append(dict(basis=basis, matrix=matrix, llr=np.clip(posterior[basis], -proposal_cap, proposal_cap)))
            trace.append(dict(step=step, basis=basis, violations=snapshots[step]['violations'], edges=graph.edges))
    elif mode == 'adaptive':
        posterior = prior.copy()
        for step in range(1, rounds + 1):
            if step > 1:
                basis, matrix, graph = systematic(keys, posterior)
                work.update(basis_builds=1, elimination_input_rows=len(keys))
            # Reliability changes the representation, never the original unary likelihood.
            snapshots, meta = belief_propagation(graph, prior, inner, .5, 30., (inner,))
            posterior = snapshots[inner]['llr']
            work['bp_edge_updates'] += meta['edge_message_updates']
            proposals.append(dict(basis=basis, matrix=matrix, llr=np.clip(posterior[basis], -proposal_cap, proposal_cap)))
            trace.append(dict(step=step * inner, basis=basis, violations=snapshots[inner]['violations'], edges=graph.edges))
    return proposals, dict(seconds=time.perf_counter() - started, mode=mode, rounds=rounds, inner=inner,
        proposal_cap=proposal_cap, trace=trace, work=dict(work),
        distinct_bases=len({tuple(p['basis']) for p in proposals}), reset_original_prior=True,
        paper_faithful_abp=False, guide_only=True)


def mixture_log_probability(values, proposals):
    values = np.asarray(values, dtype=np.uint8)
    parts = [-np.logaddexp(0., -(1 - 2 * values[:, proposal['basis']].astype(float)) * proposal['llr']).sum(1)
             for proposal in proposals]
    return logsumexp(parts, axis=0) - math.log(len(proposals))


def draw(proposals, count, rng):
    if count < 1:
        raise ValueError('Require a positive sample count')
    values = np.empty((count, len(proposals[0]['matrix'])), dtype=np.uint8)
    chosen = rng.integers(len(proposals), size=count)
    for j, proposal in enumerate(proposals):
        selected = np.flatnonzero(chosen == j)
        bits = (rng.random((len(selected), len(proposal['basis']))) < expit(-proposal['llr'])).astype(np.uint8)
        # uint8 wraparound preserves parity in the binary matrix product.
        values[selected] = (bits @ proposal['matrix'].T) % 2
    return values, mixture_log_probability(values, proposals)


def estimate(keys, fields, proposals, count, rng):
    started = time.perf_counter()
    dimension = len(proposals[0]['basis'])
    values, log_q = draw(proposals, count, rng)
    scores = (1 - 2 * values.astype(float)) @ fields
    log_weights = scores - dimension * math.log(2) - log_q
    total = float(logsumexp(log_weights))
    normalized = np.exp(log_weights - total)
    ess = float(np.exp(2 * total - logsumexp(2 * log_weights)))
    packed = np.packbits(values, axis=1, bitorder='little')
    _, unique = np.unique(packed, axis=0, return_index=True)
    meta = dict(seconds=time.perf_counter() - started, log_evidence=total - math.log(count), ess=ess,
        estimated_relative_se=math.sqrt(max(0., (count / ess - 1) / (count - 1))) if count > 1 else None,
        marginals=(normalized @ values).tolist(), unique_samples=len(unique),
        sampled_log_mass=float(logsumexp(scores[unique]) - dimension * math.log(2)),
        work=dict(sampled_basis_bits=count * dimension, encoding_binary_products=count * dimension * len(keys),
            density_bernoulli_evaluations=count * dimension * len(proposals), target_character_evaluations=count * len(keys)),
        formal_numerical_certificate=False)
    return dict(values=packed, log_q=log_q, log_weights=log_weights), meta


def exact_reference(keys, fields, cap=16):
    if not keys:
        return dict(log_evidence=0., marginals=np.empty(0))
    basis, representations, relations = linear_coordinates(keys)
    dimension, codimension = len(basis), len(relations)
    if min(dimension, codimension) > cap:
        return None
    if dimension <= codimension:
        states = np.arange(1 << dimension, dtype=np.uint64)
        values = np.array([np.bitwise_count(states & np.uint64(mask)) & 1 for mask in representations]).T
        scores = (1 - 2 * values.astype(float)) @ fields
        log_total = float(logsumexp(scores))
        return dict(log_evidence=log_total - dimension * math.log(2), marginals=np.exp(scores - log_total) @ values)
    states = np.arange(1 << codimension, dtype=np.int64)
    columns = [sum(((row >> i) & 1) << j for j, row in enumerate(relations)) for i in range(len(keys))]
    probabilities, zero_probabilities = expit(-2 * fields), expit(2 * fields)
    forward = np.zeros((len(keys) + 1, len(states))); forward[0, 0] = 1.
    for i, (column, p1) in enumerate(zip(columns, probabilities)):
        forward[i + 1] = zero_probabilities[i] * forward[i] + p1 * forward[i, states ^ column]
    mass = forward[-1, 0]
    if not mass > 0:
        raise ArithmeticError('Positive syndrome reference underflowed')
    backward = np.zeros(len(states)); backward[0] = 1.
    marginals = np.empty(len(keys))
    for i in reversed(range(len(keys))):
        column, p1 = columns[i], probabilities[i]
        marginals[i] = p1 * (forward[i] @ backward[states ^ column]) / mass
        backward = zero_probabilities[i] * backward + p1 * backward[states ^ column]
    log_evidence = math.log(mass) + codimension * math.log(2) + float((np.logaddexp(fields, -fields) - math.log(2)).sum())
    return dict(log_evidence=log_evidence, marginals=marginals)


def panel(source, out, declare_only=False):
    if declare_only:
        out.mkdir(parents=True, exist_ok=False); (out / 'sources').mkdir()
        paths = [Path(__file__), ROOT / 'tests/polar_pair_guided_groups_test.py', ROOT / 'framework/polar_tractable.py',
            ROOT / 'baselines/polar.py', *(Path(__file__).with_name(name) for name in ('diagnose_pair_soft_groups.py',
            'diagnose_pair_activation.py', 'diagnose_pair_groups.py', 'diagnose_pair_amplitude.py',
            'diagnose_pair_amplitude_large.py', 'diagnose_cell_affine_basis.py', 'diagnose_cell_bp.py',
            'diagnose_cell_beam.py', 'diagnose_cell_likelihood.py', 'diagnose_joint_prefix.py'))]
        inputs = [source / 'profiles.jsonl', *(source / f'basis_{seed}.json' for seed in (4511, 4513, 4515))]
        design = dict(scope='All48 prior query points with maximum component exponent at least8;22 exact and26 unresolved.',
            target='Original soft reference probability P0(C); not the complete physical posterior.',
            modes=['basis', 'static', 'adaptive'], rounds=10, inner=5, samples=1024, replicates=4,
            proposal_cap=12., damping=.5, message_cap=30.,
            adaptation='Choose strongest independent character positions from previous posterior; reset BP to original likelihood.',
            proposal='Uniform mixture of original basis product and10 checkpoint products; all component densities evaluated.',
            blocks='Independent span components estimated separately with independent draws; rank-one components exact.',
            budget='Fixed counts; no tuning or stopping on observed accuracy. Guide/source cost charged to every replicate.',
            source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
        (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
        for path in paths:
            shutil.copy2(path, out / 'sources' / path.name)
        return
    design = json.loads((out / 'design.json').read_text())
    for section in ('source_sha256', 'input_sha256'):
        for path, digest in design[section].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Changed declared input: {path}')
    (out / 'draws').mkdir(); (out / 'guides').mkdir()
    records = [json.loads(line) for line in (source / 'profiles.jsonl').read_text().splitlines()]
    selected = [row for row in records if row['query'] and row['query']['maximum_exponent'] >= 8]
    if len(selected) != 48:
        raise ValueError('Declared source panel changed')
    count = 0
    with (out / 'queries.jsonl').open('x') as handle:
        for record in selected:
            basis = json.loads((source / f"basis_{record['seed']}.json").read_text())
            equations = basis['equations'][:record['rank']]
            if record['arm'] == 'truth_observer':
                equations = [(key, (key & basis['observer_truth']).bit_count() % 2) for key, _ in equations]
            started = time.perf_counter()
            reduced = contract(basis['fields'], equations)
            setup_seconds = time.perf_counter() - started
            references, exact_constant = {}, reduced['offset']
            nontrivial = []
            for j, block in enumerate(reduced['blocks']):
                indices = block['indices']
                keys, fields = [reduced['keys'][i] for i in indices], reduced['fields'][indices]
                if block['exponent'] == 0:
                    exact_constant += float((np.logaddexp(fields, -fields) - math.log(2)).sum())
                    continue
                nontrivial.append((j, keys, fields))
                references[j] = exact_reference(keys, fields)
            if record['query']['complete']:
                reference_value = exact_constant + sum(references[j]['log_evidence'] for j, _, _ in nontrivial)
                if abs(reference_value - record['query']['log_mass']) > 1e-10:
                    raise AssertionError('New positive reference disagrees with archived exact mass')
            stem = f"{record['seed']}_{record['arm']}_{record['rank']}"
            for mode_index, mode in enumerate(design['modes']):
                prepared, guide_seconds, guide_work = [], 0., Counter()
                saved_guides = []
                for j, keys, fields in nontrivial:
                    proposals, meta = build_guides(keys, fields, mode, design['rounds'], design['inner'], design['proposal_cap'])
                    guide_seconds += meta['seconds']; guide_work.update(meta['work'])
                    prepared.append((j, keys, fields, proposals, meta))
                    saved_guides.append(dict(block=j, keys=keys, fields=fields.tolist(), meta=meta,
                        proposals=[dict(basis=p['basis'], llr=p['llr'].tolist()) for p in proposals],
                        exact_reference=None if references[j] is None else dict(log_evidence=references[j]['log_evidence'],
                            marginals=references[j]['marginals'].tolist())))
                (out / 'guides' / f'{stem}_{mode}.json').write_text(json.dumps(saved_guides, allow_nan=False) + '\n')
                for replicate in range(design['replicates']):
                    row = dict(seed=record['seed'], arm=record['arm'], rank=record['rank'], mode=mode, replicate=replicate,
                        exact_log_mass=record['query']['log_mass'], log_mass=exact_constant, blocks=[],
                        setup_seconds=setup_seconds, guide_seconds=guide_seconds, sampling_seconds=0.,
                        work=dict(guide_work), reference_scope_only=True, oracle_group=record['arm'] == 'truth_observer')
                    sample_work = Counter()
                    for j, keys, fields, proposals, guide_meta in prepared:
                        sampling_started = time.perf_counter()
                        rng = np.random.default_rng(np.random.SeedSequence([55129, record['seed'], record['rank'],
                            int(record['arm'] == 'truth_observer'), mode_index, replicate, j]))
                        arrays, estimate_meta = estimate(keys, fields, proposals, design['samples'], rng)
                        row['log_mass'] += estimate_meta['log_evidence']
                        row['sampling_seconds'] += time.perf_counter() - sampling_started
                        sample_work.update(estimate_meta['work'])
                        ref = references[j]
                        if ref is not None:
                            estimate_meta.update(log_evidence_error=estimate_meta['log_evidence'] - ref['log_evidence'],
                                marginal_max_error=float(np.max(abs(np.array(estimate_meta['marginals']) - ref['marginals']))),
                                exact_sampled_mass=math.exp(estimate_meta['sampled_log_mass'] - ref['log_evidence']))
                        row['blocks'].append(dict(block=j, distinct_bases=guide_meta['distinct_bases'], **estimate_meta))
                        np.savez_compressed(out / 'draws' / f'{stem}_{mode}_{replicate}_{j}.npz', **arrays)
                    row['work'] = dict(Counter(row['work']) + sample_work)
                    row['query_seconds'] = setup_seconds + guide_seconds + row['sampling_seconds']
                    if row['exact_log_mass'] is not None:
                        row['log_mass_error'] = row['log_mass'] - row['exact_log_mass']
                    handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush(); count += 1
                print(dict(seed=record['seed'], arm=record['arm'], rank=record['rank'], mode=mode,
                    last_error=row.get('log_mass_error'), seconds=round(row['query_seconds'], 4)), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', queries=48, rows=count)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.out, args.declare_only)
