"""Fixed large-payload pair-discovery gate for the positive joint train, with original-channel list controls."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_affine_basis import affine_cell
from diagnose_cell_joint_constraints import cell_scl
from diagnose_cell_likelihood import affine_scl, difference_constraints
from diagnose_cell_relational import root_cell
from diagnose_joint_prefix import payload_from_path
from diagnose_pair_amplitude import PairAmplitude
from replicate_cell_joint_search import physical_scores


def coordinates(keys, b, constraints):
    cells = [affine_cell(keys, b, path) for path in constraints]
    free = [[j for j in range(b - 1, -1, -1) if cell.free & (1 << j)] for cell in cells]
    dimension = max(1, *map(len, free))
    reduced = [[sum(((key >> position) & 1) << (dimension - j - 1) for j, position in enumerate(positions))
                for key in cell.keys] for cell, positions in zip(cells, free)]
    offsets = [(cell.signs < 0).astype(int) for cell in cells]
    return cells, free, reduced, offsets, dimension


def decode_coordinate(cell, free, value, dimension):
    path = cell.path + tuple((1 << position, (value >> (dimension - j - 1)) & 1) for j, position in enumerate(free))
    return payload_from_path(path)


def build_train(keys, b, channels, constraints, rank, order, progress=False):
    started = time.perf_counter()
    channels = np.asarray(channels, dtype=float)
    if channels.shape != (len(keys), 4) or not np.isfinite(channels).all():
        raise ValueError('Require finite four-state log channels')
    order = list(map(int, order))
    if sorted(order) != list(range(len(keys))):
        raise ValueError('Coordinate schedule must be a permutation')
    cells, free, reduced, offsets, dimension = coordinates(keys, b, constraints)
    engine = PairAmplitude(dimension, rank)
    for j in range(dimension):
        allowed = np.array([(j < len(free[0]) or not (x >> 1)) and (j < len(free[1]) or not (x & 1)) for x in range(4)])
        engine.cores[j][0, :, 0] = allowed / math.sqrt(int(allowed.sum()))
    setup_seconds = time.perf_counter() - started
    checkpoints = []
    for processed, i in enumerate(order, 1):
        symbols = 2 * ((np.arange(4) >> 1) ^ offsets[0][i]) + ((np.arange(4) & 1) ^ offsets[1][i])
        engine.update(reduced[0][i], reduced[1][i], channels[i, symbols] / 2)
        if processed % 128 == 0:
            checkpoints.append(dict(processed=processed, seconds=time.perf_counter() - started,
                                    log_amplitude_error=engine.log_error))
            if progress:
                print(dict(rank=rank, processed=processed, seconds=round(time.perf_counter() - started, 3)), flush=True)
    return engine, cells, free, dict(setup_seconds=setup_seconds, construction_seconds=time.perf_counter() - started,
        free_dimensions=list(map(len, free)), sites=dimension, checkpoints=checkpoints, work=dict(engine.work))


def train_candidates(keys, b, channels, constraints, rank, order, width=512, progress=False):
    engine, cells, free, meta = build_train(keys, b, channels, constraints, rank, order, progress)
    started = time.perf_counter()
    generated, work = engine.beam(width)
    pairs = [(decode_coordinate(cells[0], free[0], a, engine.b), decode_coordinate(cells[1], free[1], c, engine.b))
             for a, c, _ in generated]
    meta.update(beam_seconds=time.perf_counter() - started, beam_work=work, approximate_beam_mass=sum(p for _, _, p in generated),
                log_evidence=2 * engine.log_scale, log_amplitude_error=engine.log_error, formal_numerical_certificate=False)
    return pairs, meta


def xor_candidates(code, channels, constraints, outer_width=32, inner_width=128):
    started = time.perf_counter()
    llr = np.logaddexp(channels[:, 0], channels[:, 3]) - np.logaddexp(channels[:, 1], channels[:, 2])
    restrictions = difference_constraints(*constraints, code.payload_bits)
    differences, _, outer = affine_scl(code, llr, restrictions, outer_width)
    work, pairs = Counter(outer['work']), []
    for difference in differences:
        value, coded = integer(difference), code.encode(difference)
        equations = tuple(constraints[0]) + tuple((key, rhs ^ ((key & value).bit_count() & 1)) for key, rhs in constraints[1])
        conditional = channels[np.arange(code.n), coded] - channels[np.arange(code.n), 2 + (coded ^ 1)]
        payloads, _, meta = affine_scl(code, conditional, equations, inner_width)
        work.update(meta['work'])
        pairs.extend((integer(word), integer(word) ^ value) for word in payloads)
    return pairs, dict(seconds=time.perf_counter() - started, work=dict(work),
                       outer_width=outer_width, inner_width=inner_width, conditional_queries=len(differences))


def evaluate(code, channels, constraints, pairs, truth, retained=128):
    started = time.perf_counter()
    pairs = sorted(set(tuple(pair) for pair in pairs))
    if any(not all((word & key).bit_count() % 2 == rhs for key, rhs in path)
           for pair in pairs for word, path in zip(pair, constraints)):
        raise AssertionError('A generated pair violates its affine cell')
    scores = physical_scores(code, channels, pairs)
    order = sorted(range(len(pairs)), key=lambda j: (-scores[j], pairs[j]))
    ordered, weights = [pairs[j] for j in order], [float(scores[j]) for j in order]
    scoring_seconds = time.perf_counter() - started
    options = [pair for pair in sorted({tuple(truth), tuple(reversed(truth))})
               if all(all((word & key).bit_count() % 2 == rhs for key, rhs in path) for word, path in zip(pair, constraints))]
    if not options:
        raise ValueError('Evaluation truth has no legal role assignment')
    actual_score = float(physical_scores(code, channels, [options[0]])[0])
    true_rank = next((i + 1 for i, pair in enumerate(ordered) if pair in options), None)
    components = [set(pair[j] for pair in pairs) for j in (0, 1)]
    return dict(unique_pairs=len(pairs), true_pair_rank=true_rank, true_in_retained=true_rank is not None and true_rank <= retained,
        maximum_true_components=max(sum(pair[j] in components[j] for j in (0, 1)) for pair in options),
        best_log_weight=weights[0] if weights else None, true_log_weight=actual_score,
        truth_minus_best=actual_score - weights[0] if weights else None, physical_scoring_seconds=scoring_seconds,
        physical_symbol_scores=len(pairs) * code.n, pairs=ordered, log_weights=weights, retained=retained)


def panel(source, out, declare_only=False):
    if declare_only:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'sources').mkdir()
        paths = [Path(__file__), ROOT / 'tests/polar_pair_amplitude_large_test.py', ROOT / 'baselines/polar.py',
            ROOT / 'framework/polar_tractable.py', *(Path(__file__).with_name(name) for name in
            ('diagnose_pair_amplitude.py', 'diagnose_cell_affine_basis.py', 'diagnose_cell_beam.py',
             'diagnose_cell_joint_constraints.py', 'diagnose_cell_likelihood.py', 'diagnose_cell_relational.py',
             'diagnose_joint_prefix.py', 'replicate_cell_joint_search.py'))]
        contexts = json.loads((source / 'contexts.json').read_text())
        inputs = [source / 'contexts.json', *(source / c['input_file'] for c in contexts)]
        design = dict(scope='All three archived AT b87 supplied-pair contexts; oracle containing cells and Gaussian outside.',
            ranks=[8, 16], schedules=['native', 'bit_reverse'], train_beam=512, retained=128,
            controls=dict(projected_joint_scl=512, xor_outer=32, xor_inner=128),
            success='A newly recovered true pair in the physically ranked top128 at reported total work.',
            stopping='Every context, both ranks and schedules; no truth-guided selection or post-failure widening.',
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
        (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
        for path in paths:
            shutil.copy2(path, out / 'sources' / path.name)
        return
    design = json.loads((out / 'design.json').read_text())
    for group in ('source_sha256', 'input_sha256'):
        for path, digest in design[group].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Declared source/input changed: {path}')
    count = 0
    with (out / 'queries.jsonl').open('x') as handle:
        for context in json.loads((source / 'contexts.json').read_text()):
            code = PolarCode(context['payload_bits'], context['code_length'], context['crc_bits'])
            generator = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
            if hashlib.sha256(generator.tobytes()).hexdigest() != context['generator_sha256']:
                raise ValueError('Archived code generator changed')
            keys = [integer(row) for row in generator.T]
            with np.load(source / context['input_file']) as data:
                channels = data['channels']
            constraints = tuple(tuple(tuple(row) for row in path) for path in context['constraints'])
            for name in ['joint512', 'xor32x128', *[f'tt{rank}_{schedule}' for rank in design['ranks'] for schedule in design['schedules']]]:
                started = time.perf_counter()
                if name == 'joint512':
                    pairs, _, meta = cell_scl(code, channels, root_cell(keys, code.payload_bits, constraints), 512, True)
                elif name == 'xor32x128':
                    pairs, meta = xor_candidates(code, channels, constraints)
                else:
                    rank, schedule = name[2:].split('_', 1)
                    order = list(range(code.n))
                    if schedule == 'bit_reverse':
                        order = sorted(order, key=lambda i: integer(bits(i, code.n.bit_length() - 1)[::-1]))
                    pairs, meta = train_candidates(keys, code.payload_bits, channels, constraints, int(rank), order, 512, True)
                receiver_seconds = time.perf_counter() - started
                evaluated = evaluate(code, channels, constraints, pairs, context['actual_pair'])
                row = dict(seed=context['seed'], frame=context['frame'], arm=name, meta=meta, evaluation=evaluated,
                    receiver_seconds=receiver_seconds + evaluated['physical_scoring_seconds'],
                    whole_pair_context_supplied=True, gaussian_outside=True)
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                count += 1
                print(dict(seed=context['seed'], arm=name, true_rank=evaluated['true_pair_rank'],
                    true_components=evaluated['maximum_true_components'], seconds=round(row['receiver_seconds'], 3)), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', records=count)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.out, args.declare_only)
