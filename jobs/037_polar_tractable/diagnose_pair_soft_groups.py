"""Weighted affine-group normalizers: exact direct-sum contraction and a bounded cost audit."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_pair_activation import ROOT, pack, prepare
from diagnose_pair_groups import reduce_equation
from diagnose_cell_affine_basis import affine_cell
from framework.polar_tractable import integer
from baselines.polar import PolarCode


def linear_coordinates(keys):
    pivots, basis, representations, dependencies = {}, [], [], []
    for i, key in enumerate(keys):
        row, representation, relation = int(key), 0, 1 << i
        while row and row.bit_length() - 1 in pivots:
            previous, coordinate, label = pivots[row.bit_length() - 1]
            row ^= previous; representation ^= coordinate; relation ^= label
        if row:
            coordinate = 1 << len(basis)
            pivots[row.bit_length() - 1] = (row, representation ^ coordinate, relation)
            basis.append(i)
            representation = coordinate
        else:
            dependencies.append(relation)
        representations.append(representation)
    return basis, representations, dependencies


def soft_basis(model):
    order = sorted(range(len(model['keys'])), key=lambda j: (-abs(model['fields'][j]), model['keys'][j]))
    keys = [model['keys'][j] for j in order]
    basis, representations, _ = linear_coordinates(keys)
    if len(basis) != model['r']:
        raise ValueError('The declared basis audit requires full character span')
    chosen = set(basis)
    return dict(keys=[keys[j] for j in basis], fields=np.array([model['fields'][order[j]] for j in basis]),
        remaining=[(representations[j], float(model['fields'][order[j]])) for j in range(len(keys)) if j not in chosen])


def components(keys):
    basis, _, dependencies = linear_coordinates(keys)
    parents = list(range(len(keys)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for relation in dependencies:
        members = [j for j in range(len(keys)) if relation & (1 << j)]
        for j in members[1:]:
            parents[root(j)] = root(members[0])
    grouped = defaultdict(list)
    for j in range(len(keys)):
        grouped[root(j)].append(j)
    basis = set(basis)
    return [dict(indices=group, rank=sum(j in basis for j in group), terms=len(group),
                 exponent=min(sum(j in basis for j in group), len(group) - sum(j in basis for j in group)))
            for group in grouped.values()]


def contract(fields, equations):
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 1 or not np.isfinite(fields).all():
        raise ValueError('Require finite independent-coordinate fields')
    cell = affine_cell([1 << j for j in range(len(fields))], len(fields), equations)
    coefficients = defaultdict(float)
    for key, sign, field in zip(cell.keys, cell.signs, fields):
        coefficients[key] += float(sign * field)
    constant = coefficients.pop(0, 0.)
    terms = sorted((key, value) for key, value in coefficients.items() if value != 0.)
    keys, values = [key for key, _ in terms], np.array([value for _, value in terms])
    blocks = components(keys)
    rank = len(fields) - cell.free.bit_count()
    offset = -rank * math.log(2) + constant - float((np.logaddexp(fields, -fields) - math.log(2)).sum())
    return dict(keys=keys, fields=values, offset=offset, constraint_rank=rank, free_bits=cell.free.bit_count(), blocks=blocks,
        fixed_coordinates=sum(key == 0 for key in cell.keys), merged_coordinates=len(fields) - sum(key == 0 for key in cell.keys) - len(set(cell.keys) - {0}),
        removed_zero_fields=len(set(cell.keys) - {0}) - len(keys))


def block_log_evidence(keys, fields, method):
    basis, representations, dependencies = linear_coordinates(keys)
    dimension = len(basis) if method == 'primal' else len(dependencies)
    states = np.arange(1 << dimension, dtype=np.uint64)
    values, signs = np.zeros(len(states)), np.ones(len(states))
    if method == 'primal':
        for mask, field in zip(representations, fields):
            parity = np.bitwise_count(states & np.uint64(mask)) & 1
            values += field * (1 - 2 * parity.astype(float))
        return float(logsumexp(values) - dimension * math.log(2)), 0.
    if method != 'dual':
        raise ValueError('Unknown exact contraction')
    for i, field in enumerate(fields):
        mask = sum(((row >> i) & 1) << j for j, row in enumerate(dependencies))
        selected = (np.bitwise_count(states & np.uint64(mask)) & 1).astype(bool)
        mean = math.tanh(field)
        if not mean:
            values[selected] = -np.inf
        else:
            values[selected] += math.log(abs(mean))
            if mean < 0:
                signs[selected] *= -1
    log_sum, sign = logsumexp(values, b=signs, return_sign=True)
    if sign <= 0 or not math.isfinite(log_sum):
        raise ArithmeticError('Nonpositive or nonfinite signed dual contraction')
    result = float(log_sum + (np.logaddexp(fields, -fields) - math.log(2)).sum())
    return result, float(logsumexp(values) - log_sum)


def query(fields, equations, max_exponent=16):
    started = time.perf_counter()
    if not 0 <= max_exponent <= 24:
        raise ValueError('Require a declared enumeration cap from zero through 24')
    reduced = contract(fields, equations)
    blocks = reduced['blocks']
    meta = {key:value for key, value in reduced.items() if key not in ('keys', 'fields', 'offset')}
    meta.update(maximum_exponent=max((block['exponent'] for block in blocks), default=0),
        enumerated_states=0, complete=False, max_log_cancellation=0., formal_numerical_certificate=False)
    if meta['maximum_exponent'] > max_exponent:
        meta['seconds'] = time.perf_counter() - started
        return None, meta
    log_mass = reduced['offset']
    for block in blocks:
        indices, rank, terms = block['indices'], block['rank'], block['terms']
        method = 'primal' if rank <= terms - rank else 'dual'
        value, cancellation = block_log_evidence([reduced['keys'][j] for j in indices], reduced['fields'][indices], method)
        log_mass += value
        meta['enumerated_states'] += 1 << block['exponent']
        meta['max_log_cancellation'] = max(meta['max_log_cancellation'], cancellation)
    meta.update(complete=True, seconds=time.perf_counter() - started)
    return log_mass, meta


def panel(source, out, declare_only=False):
    if declare_only:
        out.mkdir(parents=True, exist_ok=False); (out / 'sources').mkdir()
        paths = [Path(__file__), ROOT / 'tests/polar_pair_soft_groups_test.py', ROOT / 'framework/polar_tractable.py',
            ROOT / 'baselines/polar.py', *(Path(__file__).with_name(name) for name in ('diagnose_pair_activation.py',
            'diagnose_pair_groups.py', 'diagnose_pair_amplitude.py', 'diagnose_pair_amplitude_large.py',
            'diagnose_cell_affine_basis.py', 'diagnose_cell_beam.py', 'diagnose_joint_prefix.py'))]
        contexts = json.loads((source / 'contexts.json').read_text())
        inputs = [source / 'contexts.json', *(source / c['input_file'] for c in contexts)]
        design = dict(scope='Weighted-source normalization audit, not a candidate provider or receiver.',
            contexts='All three supplied b87 contexts; strongest independent character basis.',
            path='Independent remaining characters in descending absolute field; preferred and observer-truth right-hand sides.',
            profiles='Every independent constraint rank; exact queries at ranks0,4,8,12,16,20,28,40,60,80,100,120 and full rank.',
            max_exponent=16, method='Exact fixed/duplicate contraction and binary-matroid direct sums; smaller primal/dual enumeration.',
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
    count = 0
    with (out / 'profiles.jsonl').open('x') as handle:
        for context in json.loads((source / 'contexts.json').read_text()):
            code = PolarCode(context['payload_bits'], context['code_length'], context['crc_bits'])
            encoded = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
            if hashlib.sha256(encoded.tobytes()).hexdigest() != context['generator_sha256']:
                raise ValueError('Archived generator changed')
            with np.load(source / context['input_file']) as data:
                model = prepare([integer(row) for row in encoded.T], code.payload_bits, data['channels'], context['constraints'])
            basis = soft_basis(model)
            point = pack(model, context['actual_pair'])
            truth = sum(((key & point).bit_count() % 2) << j for j, key in enumerate(basis['keys']))
            pivots, equations = {}, []
            for key, field in basis['remaining']:
                reduced, rhs, _ = reduce_equation(pivots, key, int(field < 0))
                if reduced:
                    pivots[reduced.bit_length() - 1] = (reduced, rhs)
                    equations.append((key, int(field < 0)))
            (out / f"basis_{context['seed']}.json").write_text(json.dumps(dict(keys=basis['keys'], fields=basis['fields'].tolist(),
                remaining=basis['remaining'], equations=equations, observer_truth=truth, free_bits=model['r'])) + '\n')
            selected = {0, 4, 8, 12, 16, 20, 28, 40, 60, 80, 100, 120, len(equations)}
            for rank in range(len(equations) + 1):
                for arm in ('preferred', 'truth_observer'):
                    path = equations[:rank] if arm == 'preferred' else [(key, (key & truth).bit_count() % 2) for key, _ in equations[:rank]]
                    reduced = contract(basis['fields'], path)
                    record = dict(seed=context['seed'], frame=context['frame'], arm=arm, rank=rank,
                        profile={k:v for k, v in reduced.items() if k not in ('keys', 'fields', 'offset')}, query=None)
                    if rank in selected:
                        value, meta = query(basis['fields'], path, design['max_exponent'])
                        record['query'] = dict(log_mass=value, **meta)
                    handle.write(json.dumps(record, allow_nan=False) + '\n'); handle.flush(); count += 1
            print(dict(seed=context['seed'], free_bits=model['r'], path_rank=len(equations)), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', profiles=count)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.out, args.declare_only)
