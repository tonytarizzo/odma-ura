"""Partially activated affine groups with exact Metropolis correction; conditional pair diagnostic."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from diagnose_pair_amplitude import ROOT, WALSH, compare
from diagnose_pair_amplitude_large import coordinates, decode_coordinate, evaluate
from diagnose_cell_joint_constraints import cell_scl
from diagnose_cell_relational import root_cell
from framework.polar_tractable import bits, integer
from baselines.polar import PolarCode


def prepare(keys, b, channels, constraints):
    started = time.perf_counter()
    channels = np.asarray(channels, dtype=float)
    if channels.shape != (len(keys), 4) or not np.isfinite(channels).all():
        raise ValueError('Require finite four-state log channels')
    cells, free, reduced, offsets, dimension = coordinates(keys, b, constraints)
    sizes = list(map(len, free))
    compact = [[key >> (dimension - size) for key in group] for group, size in zip(reduced, sizes)]
    coefficients = channels @ WALSH.T / 4
    fields = Counter()
    constant = float(coefficients[:, 0].sum())
    for i, (g, h) in enumerate(zip(*compact)):
        for key, field in ((g << sizes[1], coefficients[i, 1] * (-1) ** offsets[0][i]),
                           (h, coefficients[i, 2] * (-1) ** offsets[1][i]),
                           ((g << sizes[1]) | h, coefficients[i, 3] * (-1) ** (offsets[0][i] ^ offsets[1][i]))):
            fields[key] += float(field)
    constant += fields.pop(0, 0.)
    terms = [(key, value) for key, value in sorted(fields.items()) if value != 0.]
    return dict(cells=cells, free=free, sizes=sizes, dimension=dimension, r=sum(sizes),
        keys=[key for key, _ in terms], fields=np.array([value for _, value in terms]), constant=constant,
        seconds=time.perf_counter() - started)


def pack(model, pair):
    values = [sum(((word >> position) & 1) << (size - j - 1) for j, position in enumerate(positions))
              for word, positions, size in zip(pair, model['free'], model['sizes'])]
    return (values[0] << model['sizes'][1]) | values[1]


def unpack(model, value):
    values = [value >> model['sizes'][1], value & ((1 << model['sizes'][1]) - 1)]
    return tuple(decode_coordinate(cell, free, part << (model['dimension'] - size), model['dimension'])
                 for cell, free, part, size in zip(model['cells'], model['free'], values, model['sizes']))


def characters(model, value):
    return np.array([1 - 2 * ((key & value).bit_count() % 2) for key in model['keys']], dtype=float)


def activation_scale(fields, dimension):
    if dimension < 0 or not np.isfinite(fields).all():
        raise ValueError('Invalid free dimension or fields')
    if dimension == 0 or -np.expm1(-2 * abs(fields)).sum() <= dimension / 2:
        return 1.
    return float(brentq(lambda alpha: -np.expm1(-2 * alpha * abs(fields)).sum() - dimension / 2, 0., 1., xtol=1e-14))


def kernel_draw(keys, dimension, rng):
    pivots, xors = {}, 0
    for key in keys:
        while key:
            pivot = key.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = key
                break
            key ^= pivots[pivot]
            xors += 1
    free = ((1 << dimension) - 1) ^ sum(1 << p for p in pivots)
    value = integer(rng.integers(0, 2, dimension)) & free
    for pivot, row in sorted(pivots.items()):
        if (row & value).bit_count() % 2:
            value ^= 1 << pivot
    return value, dict(rank=len(pivots), nullity=dimension - len(pivots), elimination_xors=xors)


def chain(model, initial, alpha, steps, rng):
    if not 0 <= initial < 1 << model['r'] or not 0 < alpha <= 1 or steps < 1:
        raise ValueError('Invalid initial state, scale or chain length')
    started = time.perf_counter()
    current = initial
    signs = characters(model, current)
    score = model['constant'] + float(signs @ model['fields'])
    activate = -np.expm1(-2 * alpha * abs(model['fields']))
    preferred = np.sign(model['fields'])
    records, occupation, work = [], Counter(), Counter(character_evaluations=len(model['keys']))
    for _ in range(steps):
        active = np.flatnonzero((rng.random(len(activate)) < activate) & (signs == preferred))
        delta, meta = kernel_draw([model['keys'][j] for j in active], model['r'], rng)
        proposed = current ^ delta
        proposed_signs = characters(model, proposed)
        proposed_score = model['constant'] + float(proposed_signs @ model['fields'])
        log_acceptance = min(0., (1 - alpha) * (proposed_score - score))
        accepted = math.log1p(-float(rng.random())) <= log_acceptance
        records.append(dict(before=current, proposal=proposed, before_score=score, proposed_score=proposed_score,
            log_acceptance=log_acceptance, accepted=accepted, changed=accepted and bool(delta),
            active_count=len(active), **meta))
        if accepted:
            current, signs, score = proposed, proposed_signs, proposed_score
        occupation[current] += 1
        work.update(character_evaluations=len(model['keys']), bernoulli_draws=len(model['keys']),
                    free_bit_draws=model['r'], elimination_rows=len(active), elimination_xors=meta['elimination_xors'])
    return records, occupation, dict(seconds=time.perf_counter() - started, work=dict(work), final=current,
        changed=sum(row['changed'] for row in records), accepted=sum(row['accepted'] for row in records),
        mean_nullity=float(np.mean([row['nullity'] for row in records])),
        mean_acceptance_probability=float(np.mean([math.exp(row['log_acceptance']) for row in records])))


def run_case(code, channels, constraints, truth, ident, replicates, out, steps=256):
    started = time.perf_counter()
    keys = [integer(row) for row in code.encode(np.eye(code.payload_bits, dtype=np.uint8)).T]
    model = prepare(keys, code.payload_bits, channels, constraints)
    alpha = activation_scale(model['fields'], model['r'])
    setup_seconds = time.perf_counter() - started
    start_time = time.perf_counter()
    scl_pairs, _, _ = cell_scl(code, channels, root_cell(keys, code.payload_bits, constraints),
                              32 if code.payload_bits == 6 else 512, True)
    scl_evaluation = evaluate(code, channels, constraints, scl_pairs, truth)
    scl_seconds = time.perf_counter() - start_time
    best_scl = tuple(scl_evaluation['pairs'][0])
    exact = None
    if code.payload_bits == 6:
        coded = code.encode(np.array([bits(w, 6) for w in range(64)]))
        scores = channels[np.arange(code.n)[None, None], 2 * coded[:, None] + coded[None, :]].sum(2)
        exact = np.exp(scores - logsumexp(scores))
    for replicate in range(replicates):
        rng = np.random.default_rng(np.random.SeedSequence([55125, *ident.values(), replicate]))
        initial = dict(source=integer(rng.integers(0, 2, model['r'])), scl=pack(model, best_scl))
        for start_index, start in enumerate(('source', 'scl')):
            for arm_index, (arm, scale) in enumerate((('full', 1.), ('partial', alpha))):
                rng = np.random.default_rng(np.random.SeedSequence([55126, *ident.values(), replicate, start_index, arm_index]))
                records, occupation, meta = chain(model, initial[start], scale, steps, rng)
                readout_started = time.perf_counter()
                generated = sorted({initial[start], *(r['proposal'] for r in records)})
                pairs = [unpack(model, value) for value in generated]
                evaluation = evaluate(code, channels, constraints, pairs, truth)
                visited = sorted({initial[start], *occupation})
                visited_evaluation = evaluate(code, channels, constraints, [unpack(model, value) for value in visited], truth)
                readout_seconds = time.perf_counter() - readout_started
                row = dict(**ident, replicate=replicate, start=start, arm=arm, alpha=scale, free_bits=model['r'],
                    terms=len(model['keys']), setup_seconds=setup_seconds, scl_start_seconds=scl_seconds if start == 'scl' else 0.,
                    receiver_seconds=setup_seconds + meta['seconds'] + readout_seconds + (scl_seconds if start == 'scl' else 0.),
                    meta=meta, records=records, occupation=dict(occupation), evaluation=evaluation,
                    visited_evaluation=visited_evaluation, steps=steps, oracle_containing_cells=code.payload_bits == 87,
                    supplied_common_pattern=True, gaussian_outside=True)
                if exact is not None:
                    empirical = np.zeros_like(exact)
                    for value, count in occupation.items():
                        empirical[unpack(model, value)] += count / steps
                    row['occupation_metrics'] = compare(exact, empirical, truth)
                out.write(json.dumps(row, allow_nan=False) + '\n'); out.flush()
                print(dict(**ident, replicate=replicate, start=start, arm=arm, changes=meta['changed'],
                    nullity=round(meta['mean_nullity'], 2), discovered=evaluation['maximum_true_components'],
                    seconds=round(row['receiver_seconds'], 3)), flush=True)


def panel(source, small_source, out, declare_only=False):
    if declare_only:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'sources').mkdir()
        paths = [Path(__file__), ROOT / 'tests/polar_pair_activation_test.py', ROOT / 'framework/polar_tractable.py',
            ROOT / 'baselines/polar.py', *(Path(__file__).with_name(name) for name in
            ('diagnose_pair_amplitude.py', 'diagnose_pair_amplitude_large.py', 'diagnose_cell_affine_basis.py',
             'diagnose_cell_beam.py', 'diagnose_joint_prefix.py', 'diagnose_cell_joint_constraints.py',
             'diagnose_cell_likelihood.py', 'diagnose_cell_relational.py', 'replicate_cell_joint_search.py'))]
        contexts = json.loads((source / 'contexts.json').read_text())
        inputs = [source / 'contexts.json', *(source / c['input_file'] for c in contexts), small_source / 'cases.jsonl']
        inputs.extend(ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{s}/encoder.npz' for s in (3202, 3203))
        design = dict(scope='All32 stored soft cases and all three supplied b87 pair contexts; conditional diagnostic.',
            steps=256, small_replicates=1, large_replicates=4, starts=['source', 'scl'], arms=['full', 'partial'],
            scale='Fixed sum_j(1-exp(-2*alpha*abs(t_j)))=r/2, capped at1; no current-state dependence.',
            correction='Metropolis exp((1-alpha)*(physical_log_weight_new-physical_log_weight_old)).',
            readout='All proposed and visited pairs separately, original-channel ranking top128; no stationary-law claim.',
            stopping='Every case/start/arm/replicate; no scale, chain-length or initialization tuning.',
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
    with (out / 'small.jsonl').open('x') as handle:
        for record in map(json.loads, (small_source / 'cases.jsonl').read_text().splitlines()):
            bank = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{record['seed']}"
            with np.load(bank / 'encoder.npz') as data:
                amplitude = data['amplitudes'][record['pattern']]
            y, variance = np.array(record['y']), record['variance']
            channels = -.5 * (np.log(2 * math.pi * variance) +
                (y[:, None] - amplitude[:, None] * np.array([2, 0, 0, -2])) ** 2 / variance)
            run_case(PolarCode(6, 32, 8), channels, ((), ()), record['truth'],
                {k:record[k] for k in ('seed', 'pattern', 'snr', 'frame')}, design['small_replicates'], handle, design['steps'])
    with (out / 'large.jsonl').open('x') as handle:
        for context in json.loads((source / 'contexts.json').read_text()):
            with np.load(source / context['input_file']) as data:
                channels = data['channels']
            code = PolarCode(context['payload_bits'], context['code_length'], context['crc_bits'])
            if hashlib.sha256(code.encode(np.eye(code.payload_bits, dtype=np.uint8)).tobytes()).hexdigest() != context['generator_sha256']:
                raise ValueError('Archived generator changed')
            run_case(code, channels, context['constraints'], context['actual_pair'],
                {k:context[k] for k in ('seed', 'frame')}, design['large_replicates'], handle, design['steps'])
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', small_rows=128, large_rows=48)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--small-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.small_source, args.out, args.declare_only)
