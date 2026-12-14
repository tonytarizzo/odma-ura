"""Forward weighted affine groups for conditional pair inference; no complete-message initialization."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_pair_activation import ROOT, pack, prepare, unpack
from diagnose_pair_amplitude import compare
from diagnose_pair_amplitude_large import evaluate
from framework.polar_tractable import bits, integer
from baselines.polar import PolarCode


def reduce_equation(rows, key, rhs):
    xors = 0
    while key:
        pivot = key.bit_length() - 1
        if pivot not in rows:
            break
        row, value = rows[pivot]
        key, rhs = key ^ row, rhs ^ value
        xors += 1
    return key, rhs, xors


def factor_update(rows, key, field):
    reduced, rhs, xors = reduce_equation(rows, key, int(field < 0))
    magnitude = abs(field)
    if not reduced:
        return magnitude if not rhs else -magnitude, 0., reduced, rhs, xors
    return float(np.logaddexp(magnitude, -magnitude) - math.log(2)), math.tanh(magnitude), reduced, rhs, xors


def affine_point(rows, dimension, free_bits):
    free_mask = ((1 << dimension) - 1) ^ sum(1 << pivot for pivot in rows)
    value = free_bits & free_mask
    for pivot, (row, rhs) in sorted(rows.items()):
        if ((row & value).bit_count() % 2) != rhs:
            value ^= 1 << pivot
    return value


def group_mass(rows, equations):
    extended, added = dict(rows), 0
    for key, rhs in equations:
        key, rhs, _ = reduce_equation(extended, key, rhs)
        if not key:
            if rhs:
                return 0.
        else:
            extended[key.bit_length() - 1] = (key, rhs)
            added += 1
    return 2. ** (-added)


def filter_groups(model, width, rng, observer=()):
    if width < 1 or any(not 0 <= word < 1 << model['r'] for word in observer):
        raise ValueError('Invalid width or observer point')
    started = time.perf_counter()
    order = sorted(range(len(model['keys'])), key=lambda j: (-abs(model['fields'][j]), model['keys'][j]))
    groups, flags = [{} for _ in range(width)], np.ones((width, len(observer)), dtype=bool)
    log_evidence, trace, first_loss = model['constant'], [], None
    work = Counter()
    for processed, j in enumerate(order, 1):
        key, field = model['keys'][j], float(model['fields'][j])
        updates = [factor_update(rows, key, field) for rows in groups]
        logz = np.array([u[0] for u in updates])
        normalizer = float(logsumexp(logz))
        log_evidence += normalizer - math.log(width)
        weights = np.exp(logz - normalizer)
        # Systematic resampling is the identity at equal weights; group equations remain immutable.
        if np.all(logz == logz[0]):
            parents = np.arange(width)
        else:
            cumulative = np.cumsum(weights); cumulative[-1] = 1.
            parents = np.searchsorted(cumulative, (rng.random() + np.arange(width)) / width, side='right')
            work['resampling_steps'] += 1
        selected = [updates[j] for j in parents]
        active = rng.random(width) < np.array([u[1] for u in selected])
        parent_flags = flags[parents]
        next_flags = parent_flags.copy()
        next_groups = []
        compatible = np.array([(key & word).bit_count() % 2 == int(field < 0) for word in observer], dtype=bool)
        for i, parent in enumerate(parents):
            rows = groups[parent]
            if active[i]:
                rows = dict(rows)
                reduced, rhs = selected[i][2:4]
                rows[reduced.bit_length() - 1] = (reduced, rhs)
                next_flags[i] &= compatible
                work['basis_rows_copied'] += len(rows) - 1
            next_groups.append(rows)
        nullities = np.array([model['r'] - len(rows) for rows in next_groups])
        compatible_count = int(np.count_nonzero(next_flags.any(axis=1)))
        point_counts = next_flags.sum(axis=1)
        selected_mass = point_counts > 0
        log_truth = float(logsumexp(np.log(point_counts[selected_mass]) - nullities[selected_mass] * math.log(2))
                          - math.log(width)) if selected_mass.any() else None
        if observer and first_loss is None and not compatible_count:
            first_loss = dict(factor=processed, key=key, field=field,
                cause='resampling' if not parent_flags.any() else 'branch_sampling',
                compatible_parents_before=int(np.count_nonzero(flags.any(axis=1))),
                compatible_parents_after=int(np.count_nonzero(parent_flags.any(axis=1))))
        work.update(group_factor_queries=width, elimination_xors=sum(u[4] for u in updates), branch_draws=width,
                    active_intersections=int(active.sum()))
        work['peak_logical_basis_rows'] = max(work['peak_logical_basis_rows'], sum(map(len, next_groups)))
        trace.append(dict(factor=processed, key=key, field=field, ess=float(1 / (weights @ weights)),
            unique_parents=len(set(map(int, parents))), mean_nullity=float(nullities.mean()),
            compatible_groups=compatible_count, compatible_component_fraction=compatible_count / width,
            truth_log_probability=log_truth, minimum_compatible_nullity=int(nullities[selected_mass].min()) if selected_mass.any() else None,
            log_evidence=log_evidence))
        groups, flags = next_groups, next_flags
    return groups, dict(seconds=time.perf_counter() - started, width=width, order=order, log_evidence=log_evidence,
        first_loss=first_loss, trace=trace, work=dict(work), formal_numerical_certificate=False)


def draw_pairs(model, groups, rng):
    return [unpack(model, affine_point(rows, model['r'], integer(rng.integers(0, 2, model['r'])))) for rows in groups]


def group_table(model, groups, size):
    table = np.zeros((size, size))
    signatures = Counter(tuple(sorted(rows.items())) for rows in groups)
    for signature, copies in signatures.items():
        rows = dict(signature)
        free = [j for j in range(model['r']) if j not in rows]
        probability = copies / len(groups) / (1 << len(free))
        for value in range(1 << len(free)):
            free_bits = sum(((value >> j) & 1) << position for j, position in enumerate(free))
            table[unpack(model, affine_point(rows, model['r'], free_bits))] += probability
    return table


def snapshot(path, groups, meta):
    unique, index, labels = [], {}, []
    for rows in groups:
        signature = tuple(sorted(rows.items()))
        if signature not in index:
            index[signature] = len(unique)
            unique.append([[int(p), int(k), int(rhs)] for p, (k, rhs) in signature])
        labels.append(index[signature])
    with gzip.open(path, 'wt') as handle:
        json.dump(dict(groups=unique, labels=labels, log_evidence=meta['log_evidence']), handle)


def run_case(code, channels, constraints, truth, ident, out, folder, width=512, replicates=4):
    started = time.perf_counter()
    keys = [integer(row) for row in code.encode(np.eye(code.payload_bits, dtype=np.uint8)).T]
    model = prepare(keys, code.payload_bits, channels, constraints)
    setup_seconds = time.perf_counter() - started
    options = [pair for pair in sorted({tuple(truth), tuple(reversed(truth))})
        if all(all((word & key).bit_count() % 2 == rhs for key, rhs in path) for word, path in zip(pair, constraints))]
    observers = [pack(model, pair) for pair in options]
    exact, exact_logs = None, None
    if code.payload_bits == 6:
        coded = code.encode(np.array([bits(w, 6) for w in range(64)]))
        exact_logs = channels[np.arange(code.n)[None, None], 2 * coded[:, None] + coded[None, :]].sum(2)
        exact = np.exp(exact_logs - logsumexp(exact_logs))
    for replicate in range(replicates):
        receiver_started = time.perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence([55127, *ident.values(), replicate]))
        groups, meta = filter_groups(model, width, rng, observers)
        pairs = draw_pairs(model, groups, rng)
        evaluation = evaluate(code, channels, constraints, pairs, truth)
        receiver_seconds = time.perf_counter() - receiver_started + setup_seconds
        row = dict(**ident, replicate=replicate, meta=meta, setup_seconds=setup_seconds, receiver_seconds=receiver_seconds,
            evaluation=evaluation, free_bits=model['r'], terms=len(model['keys']),
            final_logical_basis_rows=sum(map(len, groups)), whole_pair_context_supplied=code.payload_bits == 87,
            supplied_common_pattern=True, gaussian_outside=True, observer_in_choices=False, observer_work_in_time=True)
        if exact is not None:
            audit_started = time.perf_counter()
            approximate = group_table(model, groups, 64)
            row.update(metrics=compare(exact, approximate, truth), exact_supported_mass=float(exact[approximate > 0].sum()),
                exact_truth_probability=float(sum(exact[pair] for pair in options)),
                log_evidence_error=meta['log_evidence'] - float(logsumexp(exact_logs) - math.log(4096)),
                table_audit_seconds=time.perf_counter() - audit_started)
        name = '_'.join(str(v) for v in ident.values()) + f'_{replicate}.json.gz'
        snapshot(folder / 'groups' / name, groups, meta)
        row['snapshot'] = name
        out.write(json.dumps(row, allow_nan=False) + '\n'); out.flush()
        print(dict(**ident, replicate=replicate, loss=meta['first_loss'], true_rank=evaluation['true_pair_rank'],
            true_components=evaluation['maximum_true_components'], seconds=round(receiver_seconds, 3)), flush=True)


def panel(source, small_source, out, declare_only=False):
    if declare_only:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'sources').mkdir()
        paths = [Path(__file__), ROOT / 'tests/polar_pair_groups_test.py', ROOT / 'framework/polar_tractable.py',
            ROOT / 'baselines/polar.py', *(Path(__file__).with_name(name) for name in
            ('diagnose_pair_activation.py', 'diagnose_pair_amplitude.py', 'diagnose_pair_amplitude_large.py',
             'diagnose_cell_affine_basis.py', 'diagnose_cell_beam.py', 'diagnose_joint_prefix.py',
             'diagnose_cell_joint_constraints.py', 'diagnose_cell_likelihood.py', 'diagnose_cell_relational.py',
             'replicate_cell_joint_search.py'))]
        contexts = json.loads((source / 'contexts.json').read_text())
        inputs = [source / 'contexts.json', *(source / c['input_file'] for c in contexts), small_source / 'cases.jsonl']
        inputs.extend(ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{s}/encoder.npz' for s in (3202, 3203))
        design = dict(scope='All32 stored soft cases and all three supplied b87 pair contexts; conditional forward-group diagnostic.',
            width=512, replicates=4, order='Descending absolute combined character field; ties by character key.',
            resampling='Fully adapted parent weights; systematic resampling except exact equal-weight identity.',
            branching='Active intersection with probability tanh(abs(t)) when free; fixed parities only reweight.',
            readout='One uniform point per terminal particle; physical top128; no initial complete message.',
            observer='Every legal orientation of the complete true pair; diagnostic only, never selection.',
            stopping='All declared cases/replicates; no width/order/seed tuning, SCL injection or rejuvenation.',
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
        (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
        for path in paths:
            shutil.copy2(path, out / 'sources' / path.name)
        return
    design = json.loads((out / 'design.json').read_text())
    for name in ('source_sha256', 'input_sha256'):
        for path, digest in design[name].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Declared input or source changed: {path}')
    (out / 'groups').mkdir()
    with (out / 'small.jsonl').open('x') as handle:
        for record in map(json.loads, (small_source / 'cases.jsonl').read_text().splitlines()):
            with np.load(ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{record['seed']}/encoder.npz") as data:
                amplitude = data['amplitudes'][record['pattern']]
            y, variance = np.array(record['y']), record['variance']
            channels = -.5 * (np.log(2 * math.pi * variance) +
                (y[:, None] - amplitude[:, None] * np.array([2, 0, 0, -2])) ** 2 / variance)
            run_case(PolarCode(6, 32, 8), channels, ((), ()), record['truth'],
                {k:record[k] for k in ('seed', 'pattern', 'snr', 'frame')}, handle, out, design['width'], design['replicates'])
    with (out / 'large.jsonl').open('x') as handle:
        for context in json.loads((source / 'contexts.json').read_text()):
            with np.load(source / context['input_file']) as data:
                channels = data['channels']
            code = PolarCode(context['payload_bits'], context['code_length'], context['crc_bits'])
            if hashlib.sha256(code.encode(np.eye(code.payload_bits, dtype=np.uint8)).tobytes()).hexdigest() != context['generator_sha256']:
                raise ValueError('Archived generator changed')
            run_case(code, channels, context['constraints'], context['actual_pair'],
                {k:context[k] for k in ('seed', 'frame')}, handle, out, design['width'], design['replicates'])
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', small_rows=128, large_rows=12)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--small-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.small_source, args.out, args.declare_only)
