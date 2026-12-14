"""Likelihood-defined affine blocks with exact Walsh scoring; bounded joint discovery only."""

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
from diagnose_pair_amplitude_large import evaluate
from diagnose_pair_flat_search import affine_key, fresh_estimate, point_ids, restore_proposals, selected_blocks, values_for
from diagnose_cell_joint_constraints import cell_scl
from diagnose_cell_relational import root_cell
from replicate_cell_joint_search import physical_scores
from baselines.polar import PolarCode
from framework.polar_tractable import integer


def append_independent(pivots, key):
    while key:
        pivot = key.bit_length() - 1
        if pivot not in pivots:
            pivots[pivot] = key
            return True
        key ^= pivots[pivot]
    return False


def dual_directions(basis, dimension, free):
    if len(basis) != dimension or not 0 < free <= dimension:
        raise ValueError('Require a full character basis and a positive bounded free rank')
    rows = {}
    for index, key in enumerate(basis):
        rhs = (1 << index) if index < free else 0
        while key:
            pivot = key.bit_length() - 1
            if pivot not in rows:
                rows[pivot] = (key, rhs)
                break
            previous, value = rows[pivot]
            key, rhs = key ^ previous, rhs ^ value
        if not key:
            raise ValueError('Dependent basis')
    expressions = [0] * dimension
    for pivot, (key, rhs) in sorted(rows.items()):
        remaining = key ^ (1 << pivot)
        while remaining:
            bit = remaining & -remaining
            rhs ^= expressions[bit.bit_length() - 1]
            remaining ^= bit
        expressions[pivot] = rhs
    return [sum(((value >> j) & 1) << i for i, value in enumerate(expressions)) for j in range(free)]


def choose_group(keys, fields, dimension, center, rank, mode, index, rng):
    if mode not in ('frustration', 'random') or not 0 < rank <= dimension:
        raise ValueError('Invalid group contract')
    signs = np.array([1 - 2 * ((key & center).bit_count() % 2) for key in keys])
    signed = fields * signs
    if mode == 'frustration':
        negative = sorted(np.flatnonzero(signed < 0), key=lambda j: (signed[j], keys[j]))
        shift = (index * rank) % len(negative) if negative else 0
        priority = negative[shift:] + negative[:shift]
        # A satisfied center or rank-deficient negative span still gets a defined block.
        priority += sorted(range(len(keys)), key=lambda j: (abs(fields[j]), keys[j]))
    else:
        priority = rng.permutation(len(keys)).tolist()
    chosen, pivots = [], {}
    for j in priority:
        if append_independent(pivots, keys[j]):
            chosen.append(int(j))
            if len(chosen) == rank:
                break
    if len(chosen) != rank:
        raise ValueError('Insufficient character span for the declared free rank')
    free_rows = chosen.copy()
    for j in sorted(range(len(keys)), key=lambda j: (-signed[j], keys[j])):
        if len(chosen) == dimension:
            break
        if append_independent(pivots, keys[j]):
            chosen.append(j)
    directions = dual_directions([keys[j] for j in chosen], dimension, rank)
    return directions, dict(basis_indices=chosen, free_indices=free_rows,
                            negative_free_rows=int(sum(signed[j] < 0 for j in free_rows)))


def walsh_scores(keys, fields, center, directions, constant=0.):
    size = 1 << len(directions)
    masks = [sum(((key & direction).bit_count() % 2) << j for j, direction in enumerate(directions)) for key in keys]
    signed = fields * np.array([1 - 2 * ((key & center).bit_count() % 2) for key in keys])
    scores = np.bincount(masks, weights=signed, minlength=size)
    stride = 1
    while stride < size:
        view = scores.reshape(-1, 2 * stride)
        left, right = view[:, :stride].copy(), view[:, stride:].copy()
        view[:, :stride], view[:, stride:] = left + right, left - right
        stride *= 2
    states = [center]
    for direction in directions:
        states += [state ^ direction for state in states]
    return states, scores + constant


def discover(model, bank, mode, seed, rank=8, groups=8, width=4, rounds=None):
    if not bank or min(rank, groups, width) < 1:
        raise ValueError('Require a nonempty scored bank and positive search controls')
    started = time.perf_counter()
    keys, fields, dimension = model['keys'], np.asarray(model['fields']), model['r']
    rank = min(rank, dimension)
    rounds = math.ceil(dimension / rank) if rounds is None else rounds
    if rounds < 1:
        raise ValueError('Require positive rounds')
    rng = np.random.default_rng(seed)
    cache, seen, records, trace, work = dict(bank), set(), [], [], Counter()
    for step in range(rounds):
        beam = sorted(cache, key=lambda state: (-cache[state], state))[:width]
        for center_index, center in enumerate(beam):
            for group_index in range(groups):
                directions, meta = choose_group(keys, fields, dimension, center, rank, mode,
                                                step * groups + group_index, rng)
                work.update(group_constructions=1, selected_basis_rows=dimension)
                key = affine_key(center, directions)
                if key in seen:
                    work['duplicate_groups'] += 1
                    continue
                seen.add(key)
                states, scores = walsh_scores(keys, fields, center, directions, model.get('constant', 0.))
                missing = sum(state not in cache for state in states)
                for state, score in zip(states, scores):
                    if state in cache and abs(cache[state] - score) > 1e-9:
                        raise ArithmeticError('Overlapping affine groups disagree on their target score')
                    cache[state] = float(score)
                records.append(dict(step=step, center=center, center_index=center_index, group_index=group_index,
                    directions=directions, log_local_mass=float(logsumexp(scores)), maximum_score=float(max(scores)),
                    new_states=missing, **meta))
                work.update(scored_groups=1, enumerated_members=len(states), new_states=missing,
                    projected_character_parities=len(keys) * rank, center_character_parities=len(keys),
                    walsh_additions=rank * len(states))
        trace.append(dict(round=step + 1, visited=len(cache), best_score=max(cache.values()), work=dict(work)))
    return cache, dict(seconds=time.perf_counter() - started, work=dict(work), groups=records, trace=trace,
                       rank=rank, rounds=rounds, width=width, mode=mode, invariant_sampler=False)


def observed_components(model, states, truth, constraints):
    role_maps = []
    for role, (free, size, equations) in enumerate(zip(model['free'], model['sizes'], constraints)):
        role_maps.append({sum(((word >> position) & 1) << (size - j - 1) for j, position in enumerate(free)): word
            for word in truth if all((word & key).bit_count() % 2 == rhs for key, rhs in equations)})
    target = Counter(truth); result = 0
    mask = (1 << model['sizes'][1]) - 1
    for state in states:
        found = Counter(role_maps[j][part] for j, part in enumerate((state >> model['sizes'][1], state & mask))
                        if part in role_maps[j])
        result = max(result, sum(min(count, target[word]) for word, count in found.items()))
    return result


def reference_panel(source, out, design):
    archived = [json.loads(line) for line in (source / 'queries.jsonl').read_text().splitlines()]
    with (out / 'reference.jsonl').open('x') as handle:
        for query_index, (path, block, basis, matrix) in enumerate(selected_blocks(source)):
            fields, dimension = np.array(block['fields']), len(basis)
            keys = [sum(int(bit) << j for j, bit in enumerate(row)) for row in matrix]
            model = dict(keys=keys, fields=fields, r=dimension, constant=0.)
            started = time.perf_counter()
            proposals = restore_proposals(block['keys'], block['proposals'])
            restore_seconds = time.perf_counter() - started + block['coordinate_seconds']
            all_values = values_for(range(1 << dimension), matrix)
            scores = (1 - 2 * all_values.astype(float)) @ fields
            log_total = float(logsumexp(scores)); log_p = scores - log_total
            for replicate in range(4):
                with np.load(source / 'draws' / f"{path.stem}_{replicate}_{block['block']}.npz") as data:
                    values = np.unpackbits(data['values'], axis=1, count=len(fields), bitorder='little')
                started = time.perf_counter()
                ids = point_ids(values, basis)
                bank = dict(zip(ids, map(float, (1 - 2 * values.astype(float)) @ fields)))
                preparation_seconds = restore_seconds + time.perf_counter() - started
                parent = next(row for row in archived if row['mode'] == 'adaptive' and row['replicate'] == replicate
                    and path.stem == f"{row['seed']}_{row['arm']}_{row['rank']}_adaptive")
                parent_block = next(item for item in parent['blocks'] if item['block'] == block['block'])
                row = dict(query=path.stem, block=block['block'], dimension=dimension, replicate=replicate,
                    oracle_group=parent['oracle_group'], bank_mass=float(np.exp(log_p[list(bank)]).sum()), arms={}, fresh={},
                    preparation_seconds=preparation_seconds, archived_setup_seconds=parent['setup_seconds'],
                    archived_guide_seconds=block['meta']['seconds'], archived_bank_seconds=parent_block['seconds'],
                    archived_guide_work=block['meta']['work'], archived_bank_work=parent_block['work'])
                locals_ = {'original': {}, 'bank': bank}
                for mode_index, mode in enumerate(design['modes']):
                    cache, meta = discover(model, bank, mode, [77131, query_index, replicate, mode_index],
                        design['rank'], design['groups'], width=1, rounds=1)
                    locals_[mode] = cache
                    row['arms'][mode] = dict(exact_mass=float(np.exp(log_p[list(cache)]).sum()),
                        exact_novel_mass=float(np.exp(log_p[sorted(cache.keys() - bank.keys())]).sum()), **meta)
                    with gzip.open(out / 'states' / f'reference_{query_index}_{replicate}_{mode}.json.gz', 'wt') as saved:
                        json.dump(sorted(cache.items()), saved)
                for mode_index, (mode, local) in enumerate(locals_.items()):
                    rng = np.random.default_rng(np.random.SeedSequence([77133, query_index, replicate, mode_index]))
                    estimate = fresh_estimate(proposals, basis, matrix, fields, local, 1024, rng)
                    estimate['log_evidence_error'] = estimate['log_evidence'] - log_total + dimension * math.log(2)
                    row['fresh'][mode] = estimate
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
                print(dict(reference=path.stem, replicate=replicate, bank=round(row['bank_mass'], 5),
                    coverage={mode: round(row['arms'][mode]['exact_mass'], 5) for mode in design['modes']}), flush=True)


def large_panel(source, out, design):
    with (out / 'large.jsonl').open('x') as handle:
        for context in json.loads((source / 'contexts.json').read_text()):
            started = time.perf_counter()
            code = PolarCode(context['payload_bits'], context['code_length'], context['crc_bits'])
            generator = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
            if hashlib.sha256(generator.tobytes()).hexdigest() != context['generator_sha256']:
                raise ValueError('Archived code generator changed')
            keys = [integer(row) for row in generator.T]
            with np.load(source / context['input_file']) as data:
                channels = data['channels']
            constraints = context['constraints']
            model = prepare(keys, code.payload_bits, channels, constraints)
            setup_seconds = time.perf_counter() - started
            started = time.perf_counter()
            pairs, _, scl_meta = cell_scl(code, channels, root_cell(keys, code.payload_bits, constraints), 512, True)
            baseline = evaluate(code, channels, constraints, pairs, context['actual_pair'])
            bank = dict(zip((pack(model, pair) for pair in pairs), map(float, physical_scores(code, channels, pairs))))
            scl_seconds = time.perf_counter() - started
            for mode_index, mode in enumerate(design['modes']):
                print(dict(large=context['seed'], mode=mode, stage='search', dimension=model['r']), flush=True)
                cache, meta = discover(model, bank, mode, [77135, context['seed'], mode_index],
                    design['rank'], design['groups'], design['large_width'])
                started = time.perf_counter()
                retained = sorted(cache, key=lambda state: (-cache[state], state))[:128]
                evaluation = evaluate(code, channels, constraints, [unpack(model, state) for state in retained], context['actual_pair'])
                component_count = observed_components(model, cache, context['actual_pair'], constraints)
                readout_seconds = time.perf_counter() - started
                row = dict(seed=context['seed'], mode=mode, dimension=model['r'], terms=len(model['keys']),
                    setup_seconds=setup_seconds, scl_seconds=scl_seconds, scl_meta=scl_meta, baseline=baseline,
                    meta=meta, evaluation=evaluation, generated_maximum_true_components=component_count,
                    receiver_seconds=setup_seconds + scl_seconds + meta['seconds'] + readout_seconds,
                    readout_seconds=readout_seconds, oracle_containing_cells=True, gaussian_outside=True,
                    original_physical_factors=True, invariant_sampler=False)
                with gzip.open(out / 'states' / f"large_{context['seed']}_{mode}.json.gz", 'wt') as saved:
                    json.dump(sorted(cache.items()), saved)
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
                print(dict(large=context['seed'], mode=mode, generated=component_count,
                    retained=evaluation['maximum_true_components'], seconds=round(row['receiver_seconds'], 3)), flush=True)


def panel(source, reference, out, declare_only=False):
    if declare_only:
        upstream = json.loads((reference / 'design.json').read_text())
        paths = {Path(__file__), ROOT / 'tests/polar_pair_parity_blocks_test.py',
                 Path(__file__).with_name('diagnose_pair_flat_search.py'),
                 *(ROOT / path for path in upstream['source_sha256'])}
        prior = json.loads((ROOT / 'results/polar_pair_coordinates_2026-11-05/design.json').read_text())
        paths.update(ROOT / path for path in prior['source_sha256'])
        contexts = json.loads((source / 'contexts.json').read_text())
        inputs = {source / 'contexts.json', reference / 'queries.jsonl', reference / 'design.json'}
        inputs.update(source / context['input_file'] for context in contexts)
        for path, block, _, _ in selected_blocks(reference):
            inputs.add(path)
            inputs.update(reference / 'draws' / f"{path.stem}_{replicate}_{block['block']}.npz" for replicate in range(4))
        design = dict(scope='24 saved reference banks and all three original large conditional pair contexts.',
            modes=['frustration', 'random'], rank=8, groups=8, large_width=4,
            reference_search='One round, one center; original, bank-only and discovered-union defensive proposals.',
            large_search='All SCL512 initial candidates retained; width4, ceil(free_dimension/8) rounds, top128 physical readout.',
            free_rows='Frustration: rotate negative contribution order by group_index*rank; fill deficient span by weak fields.',
            anchors='Complete the free rows by strongest signed current contributions; random arm changes free-row priority only.',
            target='All block factors; complete four-state physical factors on large contexts. No invariant sampler claim.',
            scoring='Restricted Walsh transform; charge basis construction, projections, transform, members and readout.',
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
            input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inputs)})
        out.mkdir(parents=True, exist_ok=False); (out / 'sources').mkdir()
        (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
        for path in paths:
            shutil.copy2(path, out / 'sources' / path.name)
        return
    design = json.loads((out / 'design.json').read_text())
    for section in ('source_sha256', 'input_sha256'):
        for path, digest in design[section].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Changed declared source/input: {path}')
    (out / 'states').mkdir()
    reference_panel(reference, out, design)
    large_panel(source, out, design)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', reference_rows=24, large_rows=6)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.reference, args.out, args.declare_only)
