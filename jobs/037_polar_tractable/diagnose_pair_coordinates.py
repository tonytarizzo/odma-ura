"""Informative paired-parity coordinates for the joint amplitude train; fixed-context diagnostic."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_pair_amplitude import PairAmplitude, ROOT, compare, right_canonical
from diagnose_pair_amplitude_large import build_train, coordinates, decode_coordinate, evaluate, train_candidates
from framework.polar_tractable import ParityReference, bits, independent, integer
from baselines.polar import PolarCode


def prepare(keys, b, channels, constraints):
    started = time.perf_counter()
    cells, free, reduced, offsets, dimension = coordinates(keys, b, constraints)
    sizes = list(map(len, free))
    compact = [[key >> (dimension - size) for key in group] for group, size in zip(reduced, sizes)]
    logp = channels - logsumexp(channels, axis=1, keepdims=True)
    information = math.log(4) + np.sum(np.exp(logp) * logp, axis=1)
    priorities = sorted(range(len(keys)), key=lambda j: (-information[j], j))
    pivots, rows, chosen = [{}, {}], [[], []], []
    for i in priorities:
        proposals = [p.copy() for p in pivots]
        if all(independent(compact[role][i], proposals[role]) for role in (0, 1)):
            pivots = proposals
            for role in (0, 1):
                rows[role].append(compact[role][i])
            chosen.append(i)
    for role in (0, 1):
        for j in range(sizes[role] - 1, -1, -1):
            if independent(1 << j, pivots[role]):
                rows[role].append(1 << j)
    inverse = [ParityReference._inverse(group) for group in rows]
    transformed = []
    for role in (0, 1):
        group = []
        for key in compact[role]:
            value = 0
            for j, row in enumerate(inverse[role]):
                if key & (1 << j):
                    value ^= row
            group.append(sum(((value >> j) & 1) << (dimension - j - 1) for j in range(sizes[role])))
        transformed.append(group)
    local = [j for j, (g, h) in enumerate(zip(*transformed)) if (g | h).bit_count() <= 1]
    local_set = set(local)
    remaining = [j for j in range(len(keys)) if j not in local_set]
    return dict(cells=cells, free=free, sizes=sizes, dimension=dimension, keys=transformed, offsets=offsets,
        inverse=inverse, rows=rows, selected=chosen, local=local, remaining=remaining,
        information=information.tolist(), seconds=time.perf_counter() - started)


def decode(prepared, role, coordinate):
    size, dimension = prepared['sizes'][role], prepared['dimension']
    value = sum(((coordinate >> (dimension - j - 1)) & 1) << j for j in range(size))
    original = sum(((row & value).bit_count() & 1) << j for j, row in enumerate(prepared['inverse'][role]))
    return decode_coordinate(prepared['cells'][role], prepared['free'][role], original << (dimension - size), dimension)


def build_fractional(prepared, channels, rank, passes, local_only=False, progress=False):
    started = time.perf_counter()
    dimension, sizes, keys, offsets = (prepared[k] for k in ('dimension', 'sizes', 'keys', 'offsets'))
    engine = PairAmplitude(dimension, rank)
    local_logs = np.zeros((dimension, 4))
    for j in range(dimension):
        allowed = np.array([(j < sizes[0] or not (x >> 1)) and (j < sizes[1] or not (x & 1)) for x in range(4)])
        engine.cores[j][0, :, 0] = allowed / math.sqrt(int(allowed.sum()))
    for i in prepared['local']:
        g, h = keys[0][i], keys[1][i]
        j = dimension - (g | h).bit_length() if g | h else 0
        symbols = 2 * (((np.arange(4) >> 1) if g else 0) ^ offsets[0][i]) + (((np.arange(4) & 1) if h else 0) ^ offsets[1][i])
        local_logs[j] += channels[i, symbols] / (2 * passes)
    checkpoints, local_seconds = [], 0.
    for sweep in range(passes):
        local_started = time.perf_counter()
        # Diagonal site factors require no rank truncation. The source prior is included only once.
        shifts = local_logs.max(axis=1)
        for j in range(dimension):
            engine.cores[j] *= np.exp(local_logs[j] - shifts[j])[None, :, None]
        right_canonical(engine.cores)
        norm = float(np.linalg.norm(engine.cores[0]))
        if norm <= 0 or not math.isfinite(norm):
            raise FloatingPointError('Local likelihood product has invalid norm')
        engine.cores[0] /= norm
        engine.log_scale += float(shifts.sum()) + math.log(norm)
        engine.log_error -= math.log(norm)
        engine.work['local_site_updates'] += dimension
        engine.work['qr_calls'] += dimension - 1
        local_seconds += time.perf_counter() - local_started
        if not local_only:
            for i in prepared['remaining']:
                symbols = 2 * ((np.arange(4) >> 1) ^ offsets[0][i]) + ((np.arange(4) & 1) ^ offsets[1][i])
                engine.update(keys[0][i], keys[1][i], channels[i, symbols] / (2 * passes))
        checkpoints.append(dict(pass_number=sweep + 1, seconds=time.perf_counter() - started,
            log_evidence=2 * engine.log_scale, log_amplitude_error=engine.log_error))
        if progress:
            print(dict(rank=rank, pass_number=sweep + 1, seconds=round(time.perf_counter() - started, 3)), flush=True)
    return engine, dict(passes=passes, local_seconds=local_seconds, construction_seconds=time.perf_counter() - started,
        selected_outputs=prepared['selected'], local_outputs=prepared['local'], local_factor_count=len(prepared['local']),
        remaining_factor_count=len(prepared['remaining']), free_dimensions=sizes, stored_entries=sum(c.size for c in engine.cores),
        local_reference_entries=4 * dimension, work=dict(engine.work), checkpoints=checkpoints)


def build(prepared, channels, rank, local_only=False, progress=False, passes=1):
    if not isinstance(passes, int) or passes < 1:
        raise ValueError('Require a positive integer pass count')
    if passes != 1:
        return build_fractional(prepared, channels, rank, passes, local_only, progress)
    started = time.perf_counter()
    dimension, sizes, keys, offsets = (prepared[k] for k in ('dimension', 'sizes', 'keys', 'offsets'))
    engine = PairAmplitude(dimension, rank)
    local_logs = np.zeros((dimension, 4))
    for j in range(dimension):
        for x in range(4):
            if (j >= sizes[0] and x >> 1) or (j >= sizes[1] and x & 1):
                local_logs[j, x] = -math.inf
    for i in prepared['local']:
        g, h = keys[0][i], keys[1][i]
        union = g | h
        j = dimension - union.bit_length() if union else 0
        symbols = 2 * (((np.arange(4) >> 1) if g else 0) ^ offsets[0][i]) + (((np.arange(4) & 1) if h else 0) ^ offsets[1][i])
        local_logs[j] += channels[i, symbols] / 2
    for j in range(dimension):
        # The prior is uniform on the active one- or two-bit local alphabet, including padded fixed bits.
        allowed = np.isfinite(local_logs[j])
        local_logs[j, allowed] -= math.log(int(allowed.sum())) / 2
        log_norm = float(logsumexp(2 * local_logs[j]) / 2)
        engine.cores[j][0, :, 0] = np.exp(local_logs[j] - log_norm)
        engine.log_scale += log_norm
    local_seconds = time.perf_counter() - started
    checkpoints = []
    if not local_only:
        for processed, i in enumerate(prepared['remaining'], 1):
            symbols = 2 * ((np.arange(4) >> 1) ^ offsets[0][i]) + ((np.arange(4) & 1) ^ offsets[1][i])
            engine.update(keys[0][i], keys[1][i], channels[i, symbols] / 2)
            if processed % 128 == 0:
                checkpoints.append(dict(processed=processed, seconds=time.perf_counter() - started))
                if progress:
                    print(dict(rank=rank, remaining_processed=processed, seconds=round(time.perf_counter() - started, 3)), flush=True)
    return engine, dict(local_seconds=local_seconds, construction_seconds=time.perf_counter() - started,
        selected_outputs=prepared['selected'], local_outputs=prepared['local'], local_factor_count=len(prepared['local']),
        remaining_factor_count=len(prepared['remaining']), free_dimensions=sizes, stored_entries=sum(c.size for c in engine.cores),
        local_reference_entries=4 * dimension, work=dict(engine.work), checkpoints=checkpoints)


def candidates(prepared, channels, rank, width=512, progress=False, passes=1, snapshot=None):
    engine, meta = build(prepared, channels, rank, progress=progress, passes=passes)
    started = time.perf_counter()
    beam, work = engine.beam(width)
    pairs = [(decode(prepared, 0, a), decode(prepared, 1, b)) for a, b, _ in beam]
    meta.update(beam_seconds=time.perf_counter() - started, beam_work=work,
                approximate_beam_mass=sum(p for _, _, p in beam), log_evidence=2 * engine.log_scale)
    if snapshot is not None:
        np.savez_compressed(snapshot, **{f'core{j}': c for j, c in enumerate(engine.cores)}, log_scale=engine.log_scale,
                            log_error=engine.log_error, rank=rank)
    return pairs, meta


def mapped_table(engine, prepared, size):
    table = engine.table() ** 2
    mapped = np.zeros((size, size))
    for a, b in np.ndindex(table.shape):
        mapped[decode(prepared, 0, a), decode(prepared, 1, b)] += table[a, b]
    return mapped


def panel(source, small_source, out, declare_only=False, fractional=False):
    if declare_only:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'sources').mkdir()
        paths = [Path(__file__), ROOT / 'tests/polar_pair_coordinates_test.py', ROOT / 'framework/polar_tractable.py',
            ROOT / 'baselines/polar.py', *(Path(__file__).with_name(name) for name in
            ('diagnose_pair_amplitude.py', 'diagnose_pair_amplitude_large.py', 'diagnose_cell_affine_basis.py',
             'diagnose_cell_beam.py', 'diagnose_joint_prefix.py'))]
        paths.append(Path(__file__).with_name('replicate_cell_joint_search.py'))
        contexts = json.loads((source / 'contexts.json').read_text())
        inputs = [source / 'contexts.json', *(source / c['input_file'] for c in contexts), small_source / 'cases.jsonl']
        inputs.extend(ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{s}/encoder.npz' for s in (3202, 3203))
        design = dict(scope='All three AT supplied b87 pairs plus all32 BB soft two-user cases; no complete receiver.',
            ranks=[8, 16], width=512, retained=128, selection='Descending four-state channel information; independent in both roles.',
            completion='Native free-coordinate unit rows.', local='Every transformed factor touching at most one paired site.',
            remainder='Native observation order.', controls=['native', 'same_local_first_order'],
            stopping='All stated cases and ranks; no truth-guided basis, rank or order changes.',
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
        if fractional:
            design.update(fractional=True, arms=[['single8', 8, 1], ['single16', 16, 1], ['fractional8', 8, 4]],
                controls=['single8', 'single16'],
                local='Apply every local and remaining likelihood to power1/4 in each of four passes; source prior once.',
                success='New large-pair recovery at common width512/top128, with measured total work; small exact-law controls.',
                stopping='All32 small cases and three large contexts; fixed basis/order, no further schedules or rank/beam widening.')
        (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
        for path in paths:
            shutil.copy2(path, out / 'sources' / path.name)
        return
    design = json.loads((out / 'design.json').read_text())
    for name in ('source_sha256', 'input_sha256'):
        for path, digest in design[name].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Declared source/input changed: {path}')
    small_count = 0
    with (out / 'small.jsonl').open('x') as handle:
        code = PolarCode(6, 32, 8)
        keys = [integer(row) for row in code.encode(np.eye(6, dtype=np.uint8)).T]
        signs = 1 - 2 * code.encode(np.array([bits(w, 6) for w in range(64)])).astype(int)
        for record in map(json.loads, (small_source / 'cases.jsonl').read_text().splitlines()):
            bank = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{record['seed']}"
            with np.load(bank / 'encoder.npz') as data:
                amplitude = data['amplitudes'][record['pattern']]
            y, variance = np.array(record['y']), record['variance']
            channels = -.5 * (np.log(2 * math.pi * variance) + (y[:, None] - amplitude[:, None] * np.array([2, 0, 0, -2])) ** 2 / variance)
            exact_logs = -.5 * np.sum(np.log(2 * math.pi * variance) +
                (y - amplitude * (signs[:, None] + signs[None, :])) ** 2 / variance, axis=2)
            exact = np.exp(exact_logs - logsumexp(exact_logs))
            prepared = prepare(keys, 6, channels, ((), ()))
            settings = design.get('arms', [(arm, rank, 1) for rank in design['ranks']
                for arm in ('native', 'same_local_first_order', 'parity')])
            for arm, rank, passes in settings:
                started = time.perf_counter()
                if arm not in ('native', 'same_local_first_order'):
                    engine, meta = build(prepared, channels, rank, passes=passes)
                    probability = mapped_table(engine, prepared, 64)
                else:
                    order = range(32) if arm == 'native' else prepared['local'] + prepared['remaining']
                    engine, _, _, meta = build_train(keys, 6, channels, ((), ()), rank, order)
                    probability = engine.table() ** 2
                result = dict(seed=record['seed'], pattern=record['pattern'], snr=record['snr'], frame=record['frame'],
                    rank=rank, arm=arm, passes=passes, metrics=compare(exact, probability, record['truth']), meta=meta,
                    log_evidence_error=2 * engine.log_scale - float(logsumexp(exact_logs) - math.log(4096)),
                    setup_seconds=prepared['seconds'], total_with_audit_seconds=time.perf_counter() - started)
                handle.write(json.dumps(result, allow_nan=False) + '\n')
                small_count += 1
            handle.flush()
    print('Completed32 small soft controls.', flush=True)
    count = 0
    if design.get('fractional'):
        (out / 'cores').mkdir()
    with (out / 'large.jsonl').open('x') as handle:
        for context in json.loads((source / 'contexts.json').read_text()):
            code = PolarCode(context['payload_bits'], context['code_length'], context['crc_bits'])
            generator = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
            if hashlib.sha256(generator.tobytes()).hexdigest() != context['generator_sha256']:
                raise ValueError('Archived generator changed')
            keys = [integer(row) for row in generator.T]
            with np.load(source / context['input_file']) as data:
                channels = data['channels']
            constraints = context['constraints']
            prepared = prepare(keys, code.payload_bits, channels, constraints)
            settings = design.get('arms', [(arm, rank, 1) for rank in design['ranks'] for arm in ('same_local_first_order', 'parity')])
            for arm, rank, passes in settings:
                started = time.perf_counter()
                if arm != 'same_local_first_order':
                    snapshot = out / 'cores' / f"s{context['seed']}_{arm}.npz" if design.get('fractional') else None
                    pairs, meta = candidates(prepared, channels, rank, progress=True, passes=passes, snapshot=snapshot)
                else:
                    pairs, meta = train_candidates(keys, code.payload_bits, channels, constraints, rank,
                        prepared['local'] + prepared['remaining'], progress=True)
                receiver_seconds = time.perf_counter() - started + prepared['seconds']
                result = evaluate(code, channels, constraints, pairs, context['actual_pair'])
                receiver_seconds += result['physical_scoring_seconds']
                row = dict(seed=context['seed'], frame=context['frame'], arm=arm, rank=rank, passes=passes, meta=meta,
                    setup_seconds=prepared['seconds'], receiver_seconds=receiver_seconds, evaluation=result,
                    selected_outputs=prepared['selected'], local_outputs=prepared['local'], whole_pair_context_supplied=True)
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
                count += 1
                print(dict(seed=context['seed'], rank=rank, arm=arm, true_rank=result['true_pair_rank'],
                    true_components=result['maximum_true_components'], seconds=round(receiver_seconds, 3)), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', small_rows=small_count, large_rows=count)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--small-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    parser.add_argument('--fractional', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.small_source, args.out, args.declare_only, args.fractional)
