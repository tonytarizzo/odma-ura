"""Bounded ordered-pair affine search with exact channel factors and explicit omitted-mass bounds."""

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
from scipy.special import logsumexp, roots_hermitenorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_scl, frozen_cut, load_case
from diagnose_joint_prefix import payload_from_path, short_checks

LN2 = math.log(2)
STATE_MAP = {(a, b, pa, pb): np.array([2 * (pa ^ ((a & x).bit_count() & 1)) +
              (pb ^ ((b & x).bit_count() & 1)) for x in range(4)])
             for a in range(4) for b in range(4) for pa in (0, 1) for pb in (0, 1)}


@dataclass(frozen=True)
class PairCell:
    first: tuple
    second: tuple
    phases: tuple
    free: int
    path: tuple = ()

    def split(self, key, value):
        if not key or key & ~self.free or value not in (0, 1):
            raise ValueError('Split requires a nonzero reduced character and binary value')
        pivot = 1 << (key.bit_length() - 1)
        first, second, phases = [], [], []
        for a, b, (pa, pb) in zip(self.first, self.second, self.phases):
            ca, cb = bool(a & pivot), bool(b & pivot)
            first.append(a ^ key if ca else a); second.append(b ^ key if cb else b)
            phases.append((pa ^ (value if ca else 0), pb ^ (value if cb else 0)))
        return PairCell(tuple(first), tuple(second), tuple(phases), self.free ^ pivot, (*self.path, (key, value)))

    def contains(self, value):
        return all((key & value).bit_count() % 2 == rhs for key, rhs in self.path)


def root_cell(keys, b, constraints):
    cell = PairCell(tuple(g << b for g in keys), tuple(keys), ((0, 0),) * len(keys), (1 << (2 * b)) - 1)
    for shift, path in zip((b, 0), constraints):
        for original, rhs in path:
            key = original << shift
            for row, value in cell.path:
                if key & (1 << (row.bit_length() - 1)):
                    key, rhs = key ^ row, rhs ^ value
            if not key:
                if rhs:
                    raise ValueError('Empty pair cell')
                continue
            cell = cell.split(key, rhs)
    return cell


def canonical_factor(a, b):
    """Canonical two-row span and masks expressing the supplied rows in its basis."""
    if not a or not b or a == b:
        return (0, a or b), int(bool(a)), int(bool(b))
    high, low = (a, b) if a.bit_length() >= b.bit_length() else (b, a)
    if high.bit_length() == low.bit_length():
        low ^= high
    if high & (1 << (low.bit_length() - 1)):
        high ^= low
    masks = []
    for key in (a, b):
        mask = 0
        for q, digit in ((high, 2), (low, 1)):
            if key & (1 << (q.bit_length() - 1)):
                key ^= q; mask ^= digit
        assert key == 0
        masks.append(mask)
    return (high, low), *masks


def dependency_blocks(keys):
    """Connected supports of all nonzero distinct-row checks of length three/four, plus duplicates."""
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    nonzero = sorted(key for key in groups if key)
    checks = short_checks(nonzero)
    parent = list(range(len(keys)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for group in [*groups.values(), *([groups[nonzero[j]][0] for j in check] for check in checks)]:
        for i in group[1:]:
            parent[root(i)] = root(group[0])
    blocks = {}
    for i in range(len(keys)):
        blocks.setdefault(root(i), []).append(i)
    return sorted(blocks.values(), key=lambda group: group[0]), dict(
        distinct_nonzero_rows=len(nonzero), pair_xors=len(nonzero) * (len(nonzero) - 1) // 2,
        short_checks=len(checks), check_lengths=dict(Counter(map(len, checks))))


def projected_block(cell, channels, indices, rank_cap=16):
    """Exact image and log factors on one output block; all unresolved parity values are retained."""
    if not indices or len(set(indices)) != len(indices) or 2 * len(indices) > 62:
        raise ValueError('Require a nonempty distinct block of at most 31 output coordinates')
    if rank_cap < 0:
        raise ValueError('Require a nonnegative image rank cap')
    rows = [row for i in indices for row in (cell.second[i], cell.first[i])]
    offset = sum((pb << (2 * j)) | (pa << (2 * j + 1)) for j, i in enumerate(indices)
                 for pa, pb in (cell.phases[i],))
    columns, pivots, xors, free = [], {}, 0, cell.free
    while free:
        bit = free & -free
        column = sum(int(bool(row & bit)) << j for j, row in enumerate(rows))
        reduced = column
        while reduced:
            pivot = reduced.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = reduced
                columns.append(column)
                break
            reduced ^= pivots[pivot]
            xors += 1
        free ^= bit
    if len(columns) > rank_cap:
        raise ValueError(f'Exact output image rank {len(columns)} exceeds cap {rank_cap}')
    states = np.array([offset], dtype=np.uint64)
    for column in columns:
        states = np.concatenate((states, states ^ np.uint64(column)))
    values = np.zeros(len(states))
    for j, i in enumerate(indices):
        values += channels[i, ((states >> (2 * j)) & 3).astype(np.intp)]
    return states, values, dict(rank=len(columns), entries=len(states), factor_evaluations=len(states) * len(indices),
        projection_bit_tests=len(rows) * cell.free.bit_count(), elimination_xors=xors)


def dependency_bound(cell, channels, blocks, rank_cap=16):
    """Sum exact block maxima: an admissible leaf bound, not a product-of-marginals likelihood."""
    if sorted(i for block in blocks for i in block) != list(range(len(cell.first))):
        raise ValueError('Blocks must partition every physical output factor exactly once')
    channels = np.asarray(channels, dtype=float)
    if channels.shape != (len(cell.first), 4) or not np.isfinite(channels).all():
        raise ValueError('Require finite original four-state log channels')
    started = time.perf_counter()
    upper, work, ranks, maxima = 0., Counter(), [], []
    for block in blocks:
        _, values, meta = projected_block(cell, channels, block, rank_cap)
        maximum = float(values.max())
        upper += maximum
        ranks.append(meta.pop('rank'))
        maxima.append(maximum)
        work.update(meta)
    return dict(upper=upper, block_ranks=ranks, block_maxima=maxima, work=dict(work), seconds=time.perf_counter() - started)


def shared_dependency_bound(cell, channels, blocks, shared_forms, rank_cap=16):
    """Join exact local maximum functions on common source parities, retaining every sector."""
    if not 1 <= len(shared_forms) <= 4 or any(form <= 0 for form in shared_forms):
        raise ValueError('Require one to four nonzero original source parity forms')
    if sorted(i for block in blocks for i in block) != list(range(len(cell.first))):
        raise ValueError('Blocks must partition every physical output factor exactly once')
    channels = np.asarray(channels, dtype=float)
    if channels.shape != (len(cell.first), 4) or not np.isfinite(channels).all():
        raise ValueError('Require finite original four-state log channels')
    started = time.perf_counter()
    reduced = []
    for form in shared_forms:
        phase = 0
        for row, rhs in cell.path:
            if form & (1 << (row.bit_length() - 1)):
                form, phase = form ^ row, phase ^ rhs
        if form & ~cell.free:
            raise ValueError('Shared form lies outside the source coordinates')
        reduced.append((form, phase))
    work, messages, ranks = Counter(), [], []
    for block in blocks:
        states, values, meta = projected_block(cell, channels, block, rank_cap)
        ranks.append(meta.pop('rank')); work.update(meta)
        if len(states) == 1:
            messages.append(np.full(1 << len(shared_forms), values[0]))
            continue
        rows = [row for i in block for row in (cell.second[i], cell.first[i])]
        offset = sum((pb << (2 * j)) | (pa << (2 * j + 1)) for j, i in enumerate(block)
                     for pa, pb in (cell.phases[i],))
        basis = {}
        for j, row in enumerate(rows):
            label = 1 << j
            while row:
                pivot = row.bit_length() - 1
                if pivot not in basis:
                    basis[pivot] = (row, label)
                    break
                other, mask = basis[pivot]
                row, label = row ^ other, label ^ mask
                work['shared_expression_xors'] += 1
        sectors = np.zeros(len(states), dtype=np.intp)
        for j, (form, phase) in enumerate(reduced):
            expression = 0
            while form:
                pivot = form.bit_length() - 1
                if pivot not in basis:
                    raise ValueError('Shared form is not determined by a nonconstant output block')
                row, mask = basis[pivot]
                form, expression = form ^ row, expression ^ mask
                work['shared_expression_xors'] += 1
            parity = states & np.uint64(expression)
            for shift in (32, 16, 8, 4, 2, 1):
                parity ^= parity >> shift
            phase ^= (expression & offset).bit_count() & 1
            sectors |= ((parity.astype(np.intp) & 1) ^ phase) << j
        message = np.full(1 << len(shared_forms), -np.inf)
        np.maximum.at(message, sectors, values)
        messages.append(message)
        work['sector_bit_evaluations'] += len(states) * len(shared_forms)
    allowed_values = {sum(phase << j for j, (_, phase) in enumerate(reduced))}
    free = cell.free
    while free:
        bit = free & -free
        column = sum(int(bool(form & bit)) << j for j, (form, _) in enumerate(reduced))
        allowed_values |= {value ^ column for value in allowed_values}
        free ^= bit
    allowed = np.array([value in allowed_values for value in range(1 << len(shared_forms))])
    totals = np.array(messages).sum(axis=0)
    totals[~allowed] = -np.inf
    return dict(upper=float(totals.max()), separate_upper=float(sum(message.max() for message in messages)),
        sector_upper=[float(v) if np.isfinite(v) else None for v in totals], block_ranks=ranks,
        stored_sector_entries=sum(map(len, messages)), work=dict(work), seconds=time.perf_counter() - started)


def constituent_dependency_bound(cell, channels, trellis, rank_cap=16):
    """Join constituent 3 and repetition constituent 4 in the fixed eight-by-n polar layout.

    The supplied trellis must represent the unrestricted constituent-3 projection of the encoder.
    Other constituent/CRC couplings are relaxed; returned paths are not complete messages.
    """
    if len(cell.first) != 8 * trellis.n:
        raise ValueError('Require the fixed eight-by-n polar output layout')
    channels = np.asarray(channels, dtype=float)
    if channels.shape != (len(cell.first), 4) or not np.isfinite(channels).all():
        raise ValueError('Require finite original four-state log channels')
    started = time.perf_counter(); work = Counter(); ranks = []
    tables = np.full((4, trellis.n, 4), -np.inf)
    for j in range(trellis.n):
        block = list(range(j, len(cell.first), trellis.n))
        states, values, meta = projected_block(cell, channels, block, rank_cap)
        ranks.append(meta.pop('rank')); work.update(meta)
        constituent = ((states >> 6) ^ (states >> 14)) & 3
        shared = ((states >> 8) ^ (states >> 10) ^ (states >> 12) ^ (states >> 14)) & 3
        message = np.full(16, -np.inf)
        np.maximum.at(message, (4 * shared + constituent).astype(np.intp), values)
        tables[:, j, :] = message.reshape(4, 4)
        work['sector_bit_evaluations'] += 4 * len(states)
    joined = trellis.maximize(tables)
    finite = [v for v in joined['values'] if v is not None]
    if not finite:raise AssertionError('Nonempty legal source cell has no constituent trellis path')
    return dict(upper=max(finite), shared_upper=float(tables.max(axis=2).sum(axis=1).max()),
        sector_upper=joined['values'], constituent_symbols=joined['symbols'], block_ranks=ranks,
        tables=tables, stored_sector_entries=int(tables.size), work=dict(work), trellis_work=joined['work'],
        trellis_seconds=joined['seconds'],
        seconds=time.perf_counter() - started)


def cell_query(cell, channels, mode='relational'):
    """Merge equal factor spans exactly; factorize only between the resulting blocks.

    The product of block averages is a guide, not group evidence. The Jensen lower and
    factor-maximum upper bounds are valid for the original supplied-cell channel model.
    """
    if mode not in ('individual', 'relational', 'difference'):
        raise ValueError('Unknown coordinate family')
    groups = {}
    for j, (a, b, (pa, pb)) in enumerate(zip(cell.first, cell.second, cell.phases)):
        span, ma, mb = canonical_factor(a, b)
        table = channels[j, STATE_MAP[ma, mb, pa, pb]]
        if span in groups:
            groups[span] += table
        else:
            groups[span] = table.copy()
    spans = list(groups); tables = np.array(list(groups.values()))
    guide = float((logsumexp(tables, axis=1) - 2 * LN2).sum())
    lower, upper = float(tables.mean(1).sum()), float(tables.max(1).sum())
    differences = np.column_stack((np.logaddexp(tables[:, 0], tables[:, 1]) - np.logaddexp(tables[:, 2], tables[:, 3]),
                    np.logaddexp(tables[:, 0], tables[:, 2]) - np.logaddexp(tables[:, 1], tables[:, 3]),
                    np.logaddexp(tables[:, 0], tables[:, 3]) - np.logaddexp(tables[:, 1], tables[:, 2])))
    odds = Counter()
    for (a, b), values in zip(spans, differences):
        if a:
            odds[a] += float(values[0]); odds[a ^ b] += float(values[2])
        if b:
            odds[b] += float(values[1])
    individual = set(cell.first) | set(cell.second)
    relational = {a ^ b for a, b in zip(cell.first, cell.second)}
    allowed = individual if mode == 'individual' else relational if mode == 'difference' else individual | relational
    allowed.discard(0)
    key = min(allowed, key=lambda q: (-abs(odds[q]), q)) if allowed else 0
    if cell.free and not key and mode != 'difference':
        raise ValueError('Unobserved free direction: this diagnostic requires an injective pair code')
    return dict(guide=guide, lower=lower, upper=upper, key=key, branch_log_odds=odds[key],
                blocks=len(spans), factor_entries=4 * len(spans), relational_split=bool(key and key not in individual))


def search(channels, keys, b, constraints, *, width=32, mode='relational', node_cap=50000, observer_pair=None):
    if width < 1 or node_cap < 1 or channels.shape != (len(keys), 4) or not np.isfinite(channels).all():
        raise ValueError('Require finite four-state channels and positive budgets')
    started = time.perf_counter(); root = root_cell(keys, b, constraints)
    initial_rank, dimension = len(root.path), root.free.bit_count()
    query = cell_query(root, channels, mode); beam = [(root, query)]
    nodes, factor_entries, peak, discarded, relation_splits = 1, query['factor_entries'], 1, [], 0
    trace, first_loss, complete, reason = [], None, False, 'node_cap'
    observed = None if observer_pair is None else (observer_pair[0] << b) | observer_pair[1]
    if observed is not None and not root.contains(observed):
        raise ValueError('Observer is outside the supplied root')
    for depth in range(1, dimension + 1):
        if all(info['key'] == 0 for _, info in beam):
            reason = 'difference_resolved'
            break
        if nodes + 2 * len(beam) > node_cap:
            break
        children = []
        for cell, summary in beam:
            relation_splits += int(summary['relational_split'])
            for value in (0, 1):
                child = cell.split(summary['key'], value); info = cell_query(child, channels, mode)
                children.append((child, info)); nodes += 1; factor_entries += info['factor_entries']
        children.sort(key=lambda row: (-row[1]['guide'], row[0].path))
        peak = max(peak, len(children))
        if observed is not None:
            surviving = [i for i, (cell, _) in enumerate(children) if cell.contains(observed)]
            assert len(surviving) <= 1
            rank = surviving[0] + 1 if surviving else None
            item = dict(depth=depth, true_rank=rank, best_guide=children[0][1]['guide'])
            if rank is not None:
                child, info = children[rank - 1]
                item.update(true_guide=info['guide'], true_lower=info['lower'], true_upper=info['upper'],
                            split_key=child.path[-1][0], split_value=child.path[-1][1])
            trace.append(item)
            if rank is not None and rank > width and first_loss is None:
                first_loss = dict(item, retained_threshold=children[width - 1][1]['guide'])
        for _, info in children[width:]:
            discarded.append((info['lower'] - depth * LN2, info['upper'] - depth * LN2))
        beam = children[:width]
    else:
        complete, reason = True, 'resolved'
    depth = len(beam[0][0].path) - initial_rank
    live = [(info['lower'] - depth * LN2, info['upper'] - depth * LN2) for _, info in beam]
    all_bounds = np.array([*discarded, *live])
    pairs, logs = [], []
    if complete:
        for cell, info in beam:
            value = payload_from_path(cell.path)
            pairs.append((value >> b, value & ((1 << b) - 1))); logs.append(info['guide'])
    differences = []
    if reason == 'difference_resolved':
        for cell, _ in beam:
            value = payload_from_path(cell.path)
            differences.append((value >> b) ^ (value & ((1 << b) - 1)))
        assert len(set(differences)) == len(differences)
    return dict(mode=mode, width=width, root_dimension=dimension, depth=depth, complete=complete, reason=reason,
                pairs=pairs, log_weights=logs, differences=differences, first_loss=first_loss, trace=trace,
                observed_retained=None if observed is None else any(c.contains(observed) for c, _ in beam),
                log_mean_lower=float(logsumexp(all_bounds[:, 0])), log_mean_upper=float(logsumexp(all_bounds[:, 1])),
                listed_log_mean=float(logsumexp(logs) - dimension * LN2) if complete else None,
                omitted_log_mean_upper=float(logsumexp([hi for _, hi in discarded])) if discarded else None,
                work=dict(nodes=nodes, factor_entries=factor_entries, peak_nodes=peak, discarded_cells=len(discarded),
                          relational_splits=relation_splits),
                seconds=time.perf_counter() - started, guide_is_exact_mass=False)


def conditional_readout(code, channels, constraints, result, width=128):
    """Complete receiver-generated differences with affine SCL; score the original pair channel."""
    if result['reason'] != 'difference_resolved':
        raise ValueError('Conditional readout requires resolved differences')
    started = time.perf_counter(); pairs, logs, upper, work = [], [], [], Counter()
    for delta in result['differences']:
        difference = bits(delta, code.payload_bits); coded_difference = code.encode(difference)
        paths = (*constraints[0], *((q, r ^ ((q & delta).bit_count() % 2)) for q, r in constraints[1]))
        selected = np.stack((channels[np.arange(code.n), coded_difference], channels[np.arange(code.n), 3 - coded_difference]), axis=1)
        payloads, _, meta = affine_scl(code, selected[:, 0] - selected[:, 1], paths, width)
        assert meta['free_bits'] + result['depth'] == result['root_dimension']
        second = payloads ^ difference
        encoded = code.encode(np.stack((payloads, second), axis=1))
        values = channels[np.arange(code.n)[None], (encoded[:, 0] << 1) | encoded[:, 1]].sum(1)
        pairs.extend(zip(map(integer, payloads), map(integer, second))); logs.extend(map(float, values))
        upper.append(float(logsumexp(selected, axis=1).sum() + meta['log_mass_upper']))
        work.update(meta['work'])
    listed = float(logsumexp(logs) - result['root_dimension'] * LN2)
    conditional_upper = float(logsumexp(upper) - result['root_dimension'] * LN2)
    omitted = result['omitted_log_mean_upper']
    combined_upper = conditional_upper if omitted is None else float(np.logaddexp(conditional_upper, omitted))
    order = np.argsort(-np.array(logs), kind='stable')
    return dict(pairs=[pairs[i] for i in order], log_weights=[logs[i] for i in order], listed_log_mean=listed,
                log_mean_lower=max(listed, result['log_mean_lower']), log_mean_upper=min(combined_upper, result['log_mean_upper']),
                work=dict(work), calls=len(result['differences']), width=width, seconds=time.perf_counter() - started)


def symbol_information(rho, probability, degree=128):
    """Joint/XOR symbol mutual information for Y=sqrt(rho)*(s1+s2)+N(0,1), in bits."""
    probability = np.asarray(probability, dtype=float)
    if rho < 0 or probability.shape != (4,) or np.min(probability) < 0 or abs(probability.sum() - 1) > 1e-12:
        raise ValueError('Require nonnegative SNR and four-state probability vector')
    x, weights = roots_hermitenorm(degree); weights /= np.sqrt(2 * np.pi)
    means = np.sqrt(rho) * np.array([2., 0., 0., -2.]); active = np.flatnonzero(probability)
    joint, xor = 0., 0.
    for state in active:
        y = means[state] + x; logs = -.5 * (y[:, None] - means[active]) ** 2
        mixture = logsumexp(logs + np.log(probability[active]), axis=1)
        same = np.array([((s >> 1) ^ (s & 1)) == ((state >> 1) ^ (state & 1)) for s in active])
        conditional = logsumexp(logs[:, same] + np.log(probability[active[same]] / probability[active[same]].sum()), axis=1)
        joint += probability[state] * float(weights @ (-.5 * x * x - mixture)) / LN2
        xor += probability[state] * float(weights @ (conditional - mixture)) / LN2
    return joint, xor


def load_query(source, lists, seed, frame, large=True):
    record = next(r for r in map(json.loads, (source / 'frames.jsonl').read_text().splitlines())
                  if r['seed'] == seed and r['frame'] == frame and r['split'] == 'isolate' and not r['oracle'])
    cut = next(r for r in map(json.loads, (lists / 'cuts.jsonl').read_text().splitlines())
               if r['seed'] == seed and r['frame'] == frame)
    scenario, truth = load_case(record, large); cells, states, _, _, _ = frozen_cut(scenario, record)
    query = next(q for q in cut['arms']['128']['queries'] if q['child'] == cut['true_index'])
    if len(query['cells']) != 2:
        raise ValueError('Selected context must contain two cells')
    selected = [cells[i] for i in query['cells']]; state = states[query['child']]; model = scenario.model
    p = selected[0].patterns[0]
    assert all(c.patterns == (p,) for c in selected)
    residual, variance = scenario.y - state.mean, state.variance.copy()
    for cell in selected:
        ids, mu, var = cell.moments(model); residual[ids] += mu; variance[ids] -= var
    if np.min(variance) < scenario.noise_var * (1 - 1e-9):
        raise ValueError('Removing the queried copies fell below physical noise')
    variance = np.maximum(variance, scenario.noise_var)
    a, r, d = model.amplitudes[p], residual[model.positions[p]], variance[model.positions[p]]
    sums = np.array([2., 0., 0., -2.])
    channels = (a[:, None] * r[:, None] * sums - .5 * a[:, None] ** 2 * sums ** 2) / d[:, None]
    channels -= logsumexp(channels, axis=1, keepdims=True)
    actual = [next(w for w in truth if cell.contains(model, w)) for cell in selected]
    actual_payloads = tuple(model.split(w)[1] for w in actual)
    return model, channels, tuple(c.path for c in selected), actual_payloads, query, cut['y_sha256']


def panel(out, widths=(32,), node_cap=50000, modes=('individual', 'relational')):
    out.mkdir(parents=True, exist_ok=False); (out / 'sources').mkdir()
    cases = [('results/polar_cell_beam_2026-11-05_density_large', 'results/polar_cell_likelihood_2026-11-05_pair_large', 4501, 0),
             ('results/polar_cell_pair_replication_2026-11-05/query_source', 'results/polar_cell_pair_replication_2026-11-05/joint', 4502, 1)]
    sources = [Path(__file__), ROOT / 'tests/polar_cell_relational_test.py',
               Path(__file__).with_name('diagnose_cell_likelihood.py'), Path(__file__).with_name('diagnose_joint_prefix.py')]
    design = dict(scope='Oracle-selected frozen pair contexts, truth only observes search; Gaussian outside unchanged.',
                  cases=cases, widths=widths, modes=modes, node_cap=node_cap,
                  scoring='Product of averages after exact equal-span factor merging; heuristic across dependent spans.',
                  no_truth_in_search=True, no_full_receiver=True,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  inputs_sha256={str(Path(p) / f): hashlib.sha256((ROOT / p / f).read_bytes()).hexdigest()
                                 for source, lists, _, _ in cases for p, f in [(source, 'frames.jsonl'), (lists, 'cuts.jsonl')]})
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    for p in sources:
        shutil.copy2(p, out / 'sources' / p.name)
    with (out / 'queries.jsonl').open('x') as handle:
        for source, lists, seed, frame in cases:
            tick = time.perf_counter()
            model, channels, constraints, actual, original, y_hash = load_query(ROOT / source, ROOT / lists, seed, frame)
            extraction = time.perf_counter() - tick
            coded = model.code.encode(np.array([bits(v, model.b) for v in actual]))
            true_log = float(channels[np.arange(model.code.n), (coded[0] << 1) | coded[1]].sum())
            for width in widths:
                for mode in modes:
                    result = search(channels, model.keys, model.b, constraints, width=width, mode=mode,
                                    node_cap=node_cap, observer_pair=actual)
                    result.update(seed=seed, frame=frame, actual_pair=actual, true_log_weight=true_log,
                                  cells=original['cells'], y_sha256=y_hash, extraction_seconds=extraction)
                    if mode == 'difference' and result['reason'] == 'difference_resolved':
                        result['conditional'] = conditional_readout(model.code, channels, constraints, result)
                        result['conditional']['true_pair_rank'] = next((i + 1 for i, pair in
                            enumerate(result['conditional']['pairs']) if tuple(pair) == actual), None)
                    handle.write(json.dumps(result, allow_nan=False) + '\n'); handle.flush()
                    print(json.dumps({k:result[k] for k in ['seed', 'frame', 'mode', 'width', 'depth', 'complete',
                                     'observed_retained', 'first_loss', 'seconds', 'work']}), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', records=len(cases) * len(widths) * len(modes))) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--widths', type=int, nargs='+', default=[32])
    parser.add_argument('--node-cap', type=int, default=50000)
    parser.add_argument('--modes', nargs='+', choices=['individual', 'relational', 'difference'], default=['individual', 'relational'])
    args = parser.parse_args()
    panel(args.out, tuple(args.widths), args.node_cap, tuple(args.modes))
