"""Bounded likelihood-ranked affine completion of saved joint-reference candidate banks."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_pair_guided_groups import ROOT, draw, mixture_log_probability, systematic
from diagnose_pair_soft_groups import linear_coordinates


def affine_key(center, directions):
    rows = {}
    for direction in directions:
        value = int(direction)
        if value < 0:
            raise ValueError('Require nonnegative binary vectors')
        for pivot in sorted(rows, reverse=True):
            if value & (1 << pivot):
                value ^= rows[pivot]
        if value:
            pivot = value.bit_length() - 1
            rows = {p: row ^ value if row & (1 << pivot) else row for p, row in rows.items()}
            rows[pivot] = value
    basis = tuple(rows[p] for p in sorted(rows, reverse=True))
    offset = int(center)
    if offset < 0:
        raise ValueError('Require a nonnegative affine offset')
    for row in basis:
        if offset & (1 << (row.bit_length() - 1)):
            offset ^= row
    return offset, basis


def members(key):
    offset, basis = key
    span = [offset]
    for row in basis:
        span += [value ^ row for value in span]
    return sorted(span)


def values_for(states, matrix):
    states = list(states)
    dimension = matrix.shape[1]
    if any(state < 0 or state >= 1 << dimension for state in states):
        raise ValueError('Point outside the declared binary source')
    bits = np.array([[(int(state) >> j) & 1 for j in range(dimension)] for state in states], dtype=np.uint8)
    return (bits.reshape(len(states), dimension) @ matrix.T) % 2


def point_ids(values, basis):
    return [sum(int(bit) << j for j, bit in enumerate(row)) for row in values[:, basis]]


class LocalScores:
    def __init__(self, matrix, fields, bank):
        self.matrix, self.fields = matrix, np.asarray(fields)
        self.cache = dict(bank)
        self.work = Counter()

    def __call__(self, states):
        missing = sorted(set(states) - self.cache.keys())
        if missing:
            values = values_for(missing, self.matrix)
            scores = (1 - 2 * values.astype(float)) @ self.fields
            self.cache.update(zip(missing, map(float, scores)))
        self.work.update(member_lookups=len(states), new_target_scores=len(missing),
                         target_character_evaluations=len(missing) * len(self.fields))
        return np.array([self.cache[state] for state in states])


def search(bank, matrix, fields, mode='beam', rank=8, pool_size=16, width=4):
    if not bank or mode not in ('greedy', 'beam') or min(rank, pool_size, width) < 1:
        raise ValueError('Invalid affine search contract')
    started = time.perf_counter()
    ordered = sorted(bank, key=lambda state: (-bank[state], state))
    center = ordered[0]
    directions = [state ^ center for state in ordered[1:]]
    scorer = LocalScores(matrix, fields, bank)
    if mode == 'greedy':
        basis = ()
        for direction in directions:
            basis = affine_key(0, (*basis, direction))[1]
            if len(basis) == rank:
                break
        final = [affine_key(center, basis)]
        scorer(members(final[0]))
        trace = []
        scorer.work['flats_scored'] = 1
    else:
        directions = directions[:pool_size]
        final, trace = [affine_key(center, ())], []
        for depth in range(1, rank + 1):
            candidates = set()
            for offset, basis in final:
                for direction in directions:
                    key = affine_key(offset, (*basis, direction))
                    if len(key[1]) == depth:
                        candidates.add(key)
            if not candidates:
                break
            scored = [(float(logsumexp(scorer(members(key)))), key) for key in sorted(candidates)]
            final = [key for _, key in sorted(scored, key=lambda item: (-item[0], item[1]))[:width]]
            scorer.work['flats_scored'] += len(scored)
            trace.append(dict(rank=depth, flats=len(scored), retained=len(final),
                              new_target_scores=scorer.work['new_target_scores']))
    union = sorted({state for key in final for state in members(key)})
    union_scores = scorer(union)
    result = dict(mode=mode, flats=[dict(offset=key[0], basis=list(key[1])) for key in final],
        rank=max(len(key[1]) for key in final), union=union, union_scores=union_scores.tolist(),
        log_local_mass=float(logsumexp(union_scores)), trace=trace, work=dict(scorer.work),
        pool_hull=affine_key(center, directions), bank_hull=affine_key(center, [s ^ center for s in ordered[1:]]),
        seconds=time.perf_counter() - started)
    return result, scorer.cache


def restore_proposals(keys, saved):
    proposals = []
    for item in saved:
        basis = item['basis']
        order = basis + [j for j in range(len(keys)) if j not in basis]
        chosen, coordinates, _ = linear_coordinates([keys[j] for j in order])
        if chosen != list(range(len(basis))):
            raise ValueError('Saved proposal does not specify an independent complete basis')
        matrix = np.zeros((len(keys), len(basis)), dtype=np.uint8)
        for index, mask in zip(order, coordinates):
            matrix[index] = [(mask >> j) & 1 for j in range(len(basis))]
        proposals.append(dict(basis=basis, matrix=matrix, llr=np.array(item['llr'])))
    return proposals


def corrected_log_probability(states, values, proposals, local):
    original = mixture_log_probability(values, proposals)
    if not local:
        return original
    log_total = float(logsumexp(list(local.values())))
    restricted = np.array([local.get(state, -np.inf) - log_total for state in states])
    return np.logaddexp(original, restricted) - math.log(2)


def fresh_estimate(proposals, basis, matrix, fields, local, count, rng):
    started = time.perf_counter()
    use_local = rng.random(count) < .5 if local else np.zeros(count, dtype=bool)
    values = np.empty((count, len(fields)), dtype=np.uint8)
    if (~use_local).any():
        values[~use_local], _ = draw(proposals, int((~use_local).sum()), rng)
    if use_local.any():
        states = sorted(local)
        scores = np.array([local[state] for state in states])
        selected = rng.choice(len(states), size=int(use_local.sum()), p=np.exp(scores - logsumexp(scores)))
        values[use_local] = values_for([states[j] for j in selected], matrix)
    ids = point_ids(values, basis)
    log_q = corrected_log_probability(ids, values, proposals, local)
    scores = (1 - 2 * values.astype(float)) @ fields
    weights = scores - len(basis) * math.log(2) - log_q
    normalized = np.exp(weights - logsumexp(weights))
    return dict(log_evidence=float(logsumexp(weights) - math.log(count)),
        marginals=(normalized @ values).tolist(), seconds=time.perf_counter() - started,
        work=dict(target_scores=count, target_character_evaluations=count * len(fields),
            density_component_evaluations=(count + int((~use_local).sum())) * len(proposals)))


def selected_blocks(source):
    selected = []
    for path in sorted((source / 'guides').glob('*_adaptive.json')):
        for block in json.loads(path.read_text()):
            started = time.perf_counter()
            basis, matrix, _ = systematic(block['keys'], 2 * np.array(block['fields']))
            block['coordinate_seconds'] = time.perf_counter() - started
            if 8 < len(basis) <= 16:
                selected.append((path, block, basis, matrix))
    if len(selected) != 6:
        raise ValueError('Declared six-block source changed')
    return selected


def panel(source, out, declare_only=False):
    selected = selected_blocks(source)
    if declare_only:
        upstream = json.loads((source / 'design.json').read_text())
        for path, digest in upstream['source_sha256'].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Upstream source changed: {path}')
        paths = [Path(__file__), ROOT / 'tests/polar_pair_flat_search_test.py',
                 *(ROOT / path for path in upstream['source_sha256'])]
        inputs = {path for path, _, _, _ in selected} | {source / 'queries.jsonl', source / 'complete.json', source / 'design.json'}
        for path, block, _, _ in selected:
            inputs.update(source / 'draws' / f"{path.stem}_{replicate}_{block['block']}.npz" for replicate in range(4))
        design = dict(scope='All six saved adaptive blocks with 9..16 free bits, four banks each; reference only.',
            rank=8, width=4, direction_pool=16, fresh_samples=1024, replicates=4,
            controls=['saved bank', 'greedy rank8 using all bank directions', 'beam4 using top16 directions',
                      'additional q draws matching beam new-target-score count'],
            target='Original conditioned soft-reference block law; no full-message or full-receiver claim.',
            costs='Archived source/guide/bank costs plus preparation, search and readout; exact evaluation excluded.',
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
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
                raise ValueError(f'Changed declared input: {path}')
    archived = [json.loads(line) for line in (source / 'queries.jsonl').read_text().splitlines()]
    (out / 'banks').mkdir()
    rows = []
    with (out / 'fits.jsonl').open('x') as handle:
        for query_index, (path, block, basis, matrix) in enumerate(selected):
            keys, fields, dimension = block['keys'], np.array(block['fields']), len(basis)
            started = time.perf_counter()
            proposals = restore_proposals(keys, block['proposals'])
            restore_seconds = time.perf_counter() - started
            # Exhaustive truth is reserved for evaluation after fitting, never used by search.
            all_states = list(range(1 << dimension))
            all_values = values_for(all_states, matrix)
            all_scores = (1 - 2 * all_values.astype(float)) @ fields
            log_total = float(logsumexp(all_scores)); log_p = all_scores - log_total
            log_q = mixture_log_probability(all_values, proposals)
            original_second = float(logsumexp(2 * log_p - log_q))
            for replicate in range(design['replicates']):
                with np.load(source / 'draws' / f"{path.stem}_{replicate}_{block['block']}.npz") as data:
                    sampled = np.unpackbits(data['values'], axis=1, count=len(keys), bitorder='little')
                started = time.perf_counter()
                ids = point_ids(sampled, basis)
                scores = (1 - 2 * sampled.astype(float)) @ fields
                bank = dict(zip(ids, map(float, scores)))
                preparation_seconds = time.perf_counter() - started + restore_seconds + block['coordinate_seconds']
                parent = next(row for row in archived if row['mode'] == 'adaptive' and row['replicate'] == replicate
                              and path.stem == f"{row['seed']}_{row['arm']}_{row['rank']}_adaptive")
                parent_block = next(item for item in parent['blocks'] if item['block'] == block['block'])
                row = dict(query=path.stem, block=block['block'], dimension=dimension, replicate=replicate,
                    oracle_group=parent['oracle_group'], saved_bank_mass=float(np.exp(log_p[list(bank)]).sum()),
                    archived_setup_seconds=parent['setup_seconds'], archived_guide_seconds=block['meta']['seconds'],
                    archived_bank_seconds=parent_block['seconds'], archived_bank_work=parent_block['work'],
                    archived_guide_work=block['meta']['work'], preparation_seconds=preparation_seconds, fits={})
                for mode in ('greedy', 'beam'):
                    fit, cache = search(bank, matrix, fields, mode, design['rank'], design['direction_pool'], design['width'])
                    local = dict(zip(fit['union'], fit['union_scores']))
                    mixture = corrected_log_probability(all_states, all_values, proposals, local)
                    assert abs(logsumexp(mixture)) < 1e-10
                    second = float(logsumexp(2 * log_p - mixture))
                    assert second <= original_second + math.log(2) + 1e-10
                    fit.update(exact_union_mass=float(np.exp(log_p[fit['union']]).sum()),
                        exact_novel_mass=float(np.exp(log_p[sorted(set(fit['union']) - bank.keys())]).sum()),
                        exact_all_visited_mass=float(np.exp(log_p[list(cache)]).sum()),
                        pool_hull_mass=float(np.exp(log_p[members(fit['pool_hull'])]).sum()),
                        bank_hull_mass=float(np.exp(log_p[members(fit['bank_hull'])]).sum()),
                        pool_hull_rank=len(fit['pool_hull'][1]), bank_hull_rank=len(fit['bank_hull'][1]),
                        log_second_moment=second, original_log_second_moment=original_second)
                    row['fits'][mode] = fit
                    np.savez_compressed(out / 'banks' / f'{query_index}_{replicate}_{mode}.npz',
                        states=np.array(sorted(cache), dtype=np.uint64), scores=np.array([cache[x] for x in sorted(cache)]))
                fresh = {}
                for mode_index, mode in enumerate(('original_proposal', 'greedy', 'beam')):
                    local = {} if mode == 'original_proposal' else dict(zip(row['fits'][mode]['union'],
                                                                        row['fits'][mode]['union_scores']))
                    rng = np.random.default_rng(np.random.SeedSequence([66137, query_index, replicate, mode_index]))
                    estimate = fresh_estimate(proposals, basis, matrix, fields, local, design['fresh_samples'], rng)
                    estimate['log_evidence_error'] = estimate['log_evidence'] - log_total + dimension * math.log(2)
                    estimate['marginal_max_error'] = float(np.max(abs(np.array(estimate['marginals'])
                                                                     - np.exp(log_p) @ all_values)))
                    fresh[mode] = estimate
                row['fresh'] = fresh
                extra_count = row['fits']['beam']['work']['new_target_scores']
                started = time.perf_counter()
                extra_ids = []
                if extra_count:
                    rng = np.random.default_rng(np.random.SeedSequence([66139, query_index, replicate]))
                    extra_values, _ = draw(proposals, extra_count, rng)
                    extra_scores = (1 - 2 * extra_values.astype(float)) @ fields
                    extra_ids = point_ids(extra_values, basis)
                row['extra_q'] = dict(draws=extra_count, seconds=time.perf_counter() - started,
                    exact_bank_union_mass=float(np.exp(log_p[sorted(set(bank) | set(extra_ids))]).sum()))
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush(); rows.append(row)
                print(dict(query=path.stem, replicate=replicate, bank=round(row['saved_bank_mass'], 5),
                    greedy=round(row['fits']['greedy']['exact_union_mass'], 5),
                    beam=round(row['fits']['beam']['exact_union_mass'], 5),
                    pool_rank=row['fits']['beam']['pool_hull_rank'], extra_scores=extra_count), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', rows=len(rows))) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--declare-only', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.out, args.declare_only)
