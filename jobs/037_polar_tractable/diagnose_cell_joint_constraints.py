"""Code-conditioned queries of partial joint affine cells; local supplied-context diagnostic only."""

from collections import Counter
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
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_rules
from diagnose_cell_relational import STATE_MAP, canonical_factor, cell_query, load_query, root_cell


def interleaved_key(key, b):
    if key < 0 or key >= 1 << (2 * b):
        raise ValueError('Invalid joint payload character')
    return sum(((key >> j) & 1) << (2 * j) | ((key >> (b + j)) & 1) << (2 * j + 1) for j in range(b))


def joint_rules(b, equations):
    """Rightmost pivots give all causal checks in the paired payload-bit order."""
    pivots = {}
    for original, rhs in equations:
        if rhs not in (0, 1):
            raise ValueError('Nonbinary affine right-hand side')
        key = interleaved_key(original, b)
        while key:
            pivot = key & -key
            if pivot not in pivots:
                pivots[pivot] = key, rhs; break
            row, value = pivots[pivot]; key, rhs = key ^ row, rhs ^ value
        if not key and rhs:
            raise ValueError('Empty joint affine cell')
    grouped = {}
    for pivot, (row, rhs) in pivots.items():
        index = (2 * b - pivot.bit_length()) // 2
        grouped.setdefault(index, []).append((bits(row, 2 * b), rhs))
    symbols = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
    rules = {}
    for index, rows in grouped.items():
        matrix, rhs = np.stack([row for row, _ in rows]), np.array([r for _, r in rows], dtype=np.uint8)
        current = matrix[:, 2 * index:2 * index + 2] @ symbols.T % 2
        rules[index] = matrix, rhs, current
    profile = np.cumsum([len(grouped.get(i, ())) for i in range(b)]).tolist()
    return rules, profile, 2 * b - len(pivots)


def joint_affine_scl(code, channels, equations=(), width=128, observer_pair=None):
    channels = np.asarray(channels, dtype=float)
    if (channels.shape != (code.n, 4) or np.isnan(channels).any() or np.isposinf(channels).any()
            or not np.isfinite(logsumexp(channels, axis=1)).all() or not isinstance(width, int) or width < 1):
        raise ValueError('Require nonempty four-state channel supports and positive integer width')
    started = time.perf_counter()
    rules, visible, dimension = joint_rules(code.payload_bits, equations)
    positions, crc, _, _ = affine_rules(code, ())
    symbols = np.arange(4, dtype=np.uint8); xor = symbols[:, None] ^ symbols[None, :]
    stats, discarded, trace = Counter(), [], []
    observer = None if observer_pair is None else np.array([bits(v, code.payload_bits) for v in observer_pair])
    if observer is not None:
        value = (observer_pair[0] << code.payload_bits) | observer_pair[1]
        if any((value & q).bit_count() % 2 != rhs for q, rhs in equations):
            raise ValueError('Observer outside supplied cell')

    def visit(alpha, metrics, history, start):
        paths, length = alpha.shape[:2]; stats['channel_entries'] += alpha.size
        if not paths:
            return np.empty((0, length), dtype=np.uint8), metrics, np.empty(0, dtype=int), history
        if length == 1:
            index = positions.get(start, -1)
            costs = logsumexp(alpha[:, 0], axis=1)[:, None] - alpha[:, 0]
            allowed = np.ones((paths, 4), dtype=bool)
            if 0 <= index < code.payload_bits:
                if index in rules:
                    matrix, rhs, current = rules[index]
                    known = history.transpose(0, 2, 1).reshape(paths, -1) @ matrix.T % 2
                    allowed &= ((known[:, :, None] ^ current[None]) == rhs[None, :, None]).all(1)
                    stats['affine_check_entries'] += paths * matrix.size
            else:
                for user in (0, 1):
                    value = np.zeros(paths, dtype=np.uint8) if index < 0 else history[:, user] @ crc[:, index - code.payload_bits] % 2
                    allowed &= ((symbols >> (1 - user)) & 1)[None] == value[:, None]
            extended = metrics[:, None] + costs
            valid = np.flatnonzero(allowed.ravel() & np.isfinite(extended.ravel()))
            order = valid[np.argsort(extended.ravel()[valid], kind='stable')]
            chosen_indices = order[:width]
            if len(order) > width:
                discarded.append(float(logsumexp(-extended.ravel()[order[width:]])))
                stats['pruned_prefixes'] += len(order) - width
            if observer is not None and 0 <= index < code.payload_bits:
                previous = np.all(history[:, :, :index] == observer[None, :, :index], axis=(1, 2))
                target = 2 * int(observer[0, index]) + int(observer[1, index])
                ranks = np.flatnonzero(previous[order // 4] & (order % 4 == target))
                rank = int(ranks[0] + 1) if len(ranks) else None
                trace.append(dict(payload_bits=index + 1, polar_position=start, visible_checks=visible[index],
                                  true_prefix_rank=rank, retained=rank is not None and rank <= width))
            origins, chosen = chosen_indices // 4, (chosen_indices % 4).astype(np.uint8)
            history = history[origins].copy()
            if 0 <= index < code.payload_bits:
                history[:, 0, index], history[:, 1, index] = chosen >> 1, chosen & 1
            stats['legal_extensions'] += len(valid)
            return chosen[:, None], extended.ravel()[chosen_indices], origins, history
        half = length // 2; a, b = alpha[:, :half], alpha[:, half:]
        minus = logsumexp(a[..., xor] + b[..., None, :], axis=-1)
        minus -= logsumexp(minus, axis=-1, keepdims=True)
        left, left_metrics, origins, left_history = visit(minus, metrics, history, start)
        a, b = a[origins], b[origins]
        plus = np.take_along_axis(a, left[..., None] ^ symbols, axis=-1) + b
        plus -= logsumexp(plus, axis=-1, keepdims=True)
        right, final_metrics, right_origins, history = visit(plus, left_metrics, left_history, start + half)
        return np.concatenate((left[right_origins] ^ right, right), axis=1), final_metrics, origins[right_origins], history

    normalized = channels - logsumexp(channels, axis=1, keepdims=True)
    encoded, metrics, _, payloads = visit(normalized[None], np.zeros(1), np.zeros((1, 2, code.payload_bits), dtype=np.uint8), 0)
    if len(payloads):
        actual = code.encode(payloads)
        if not np.array_equal(encoded, (actual[:, 0] << 1) | actual[:, 1]):
            raise AssertionError('Joint affine recursion changed the physical code')
    pair_ids = [tuple(map(integer, pair)) for pair in payloads]
    for first, second in pair_ids:
        value = (first << code.payload_bits) | second
        if any((value & q).bit_count() % 2 != rhs for q, rhs in equations):
            raise AssertionError('Output left the joint affine cell')
    lower = float(logsumexp(-metrics)); omitted = float(logsumexp(discarded)) if discarded else -math.inf
    return pair_ids, metrics, dict(log_mass_lower=lower, log_mass_upper=min(0., float(np.logaddexp(lower, omitted))),
        free_bits=dimension, visible_checks=visible, first_check=next((i + 1 for i, n in enumerate(visible) if n), None),
        first_truth_loss=next((r for r in trace if not r['retained']), None), observer_trace=trace,
        work=dict(stats), seconds=time.perf_counter() - started, complete=not discarded)


def project_channels(cell, channels):
    """Exact coordinate support implied by an affine cell; preserve the physical prefactor."""
    allowed = np.zeros(channels.shape, dtype=bool)
    for j, (a, b, (pa, pb)) in enumerate(zip(cell.first, cell.second, cell.phases)):
        _, ma, mb = canonical_factor(a, b)
        allowed[j, STATE_MAP[ma, mb, pa, pb]] = True
    masked = np.where(allowed, channels, -np.inf)
    constants = logsumexp(masked, axis=1)
    return masked - constants[:, None], float(constants.sum()), dict(restricted_coordinates=int((allowed.sum(1) < 4).sum()),
        allowed_symbol_states=int(allowed.sum()), singleton_coordinates=int((allowed.sum(1) == 1).sum()))


def cell_scl(code, channels, cell, width=128, projected=False, observer_pair=None):
    started = time.perf_counter()
    channels = np.asarray(channels, dtype=float)
    channels = channels - logsumexp(channels, axis=1, keepdims=True)
    if projected:
        inputs, prefactor, support = project_channels(cell, channels)
    else:
        inputs, prefactor, support = channels, 0., {}
    preparation = time.perf_counter() - started
    pairs, metrics, meta = joint_affine_scl(code, inputs, cell.path, width, observer_pair)
    metrics = metrics - prefactor
    meta['log_mass_lower'] += prefactor; meta['log_mass_upper'] += prefactor
    meta.update(projected=projected, log_channel_prefactor=prefactor, support=support,
                channel_preparation_seconds=preparation, total_query_seconds=time.perf_counter() - started)
    return pairs, metrics, meta


def json_safe(value):
    if isinstance(value, dict):
        return {key:json_safe(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):
        if value == -math.inf:
            return None
        raise ValueError('Unexpected nonfinite result')
    return value


def frozen_frontier(channels, keys, b, constraints, depth, width=32, mode='difference'):
    """Reproduce receiver proposals to a supplied depth, returning every child before that pruning."""
    if depth < 1:
        raise ValueError('Require a positive refinement depth')
    started = time.perf_counter(); root = root_cell(keys, b, constraints)
    beam = [(root, cell_query(root, channels, mode))]; nodes = 1
    for step in range(1, depth + 1):
        children = []
        for cell, info in beam:
            for value in (0, 1):
                child = cell.split(info['key'], value); summary = cell_query(child, channels, mode)
                children.append((child, summary)); nodes += 1
        children.sort(key=lambda row: (-row[1]['guide'], row[0].path))
        if step == depth:
            return root, children, dict(nodes=nodes, seconds=time.perf_counter() - started)
        beam = children[:width]


def panel(out, widths=(128,), root_widths=(128, 8192)):
    out.mkdir(parents=True, exist_ok=False); (out / 'sources').mkdir()
    cases = [('results/polar_cell_beam_2026-11-05_density_large', 'results/polar_cell_likelihood_2026-11-05_pair_large', 4501, 0, 17),
             ('results/polar_cell_pair_replication_2026-11-05/query_source', 'results/polar_cell_pair_replication_2026-11-05/joint', 4502, 1, 19)]
    paths = [Path(__file__), Path(__file__).with_name('diagnose_cell_relational.py'),
             Path(__file__).with_name('diagnose_cell_likelihood.py'), ROOT / 'tests/polar_cell_joint_constraints_test.py']
    design = dict(scope='Oracle-selected AR difference first-loss cuts; all children rescored without truth in queries.',
        cases=cases, widths=widths, root_widths=root_widths, source_beam=32, parent_score='AR block product',
        modes=['causal','projected'],negative_infinity_is_null=True,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        inputs_sha256={str(Path(p)/f):hashlib.sha256((ROOT/p/f).read_bytes()).hexdigest()
                       for source,lists,_,_,_ in cases for p,f in [(source,'frames.jsonl'),(lists,'cuts.jsonl')]})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for path in paths:
        shutil.copy2(path,out/'sources'/path.name)
    with (out/'cuts.jsonl').open('x') as handle:
        for source, lists, seed, frame, depth in cases:
            model, channels, constraints, truth, original, y_hash = load_query(ROOT/source, ROOT/lists, seed, frame)
            root, children, extraction = frozen_frontier(channels, model.keys, model.b, constraints, depth)
            true_value = (truth[0] << model.b) | truth[1]
            true_index = next(i for i,(cell,_) in enumerate(children) if cell.contains(true_value))
            result = dict(seed=seed, frame=frame, depth=depth, y_sha256=y_hash, cells=original['cells'],
                          true_index=true_index, old_rank=true_index+1, actual_pair=truth, source_extraction=extraction,
                          root_dimension=root.free.bit_count(), children=len(children), roots={}, arms={})
            _, base_profile, _ = joint_rules(model.b,root.path)
            for projected in (False,True):
                mode='projected' if projected else 'causal'
                for width in root_widths:
                    pairs,metrics,meta = cell_scl(model.code,channels,root,width,projected,truth)
                    values=[(u<<model.b)|v for u,v in pairs]
                    scores=[]; coverage=[]
                    for cell,_ in children:
                        chosen=[i for i,value in enumerate(values) if cell.contains(value)]
                        scores.append(float(logsumexp(-metrics[chosen])-root.free.bit_count()*math.log(2)) if chosen else None)
                        coverage.append(len(chosen))
                    rank=None if scores[true_index] is None else 1+sum(v is not None and v>scores[true_index]+1e-9 for v in scores)
                    result['roots'][mode+str(width)]=dict(pairs=pairs,log_weights=(-metrics).tolist(),meta=meta,
                          child_scores=scores,child_coverage=coverage,true_child_rank=rank,
                          true_pair_rank=pairs.index(truth)+1 if truth in pairs else None)
                    print('root',seed,mode,width,'true pair',result['roots'][mode+str(width)]['true_pair_rank'],
                          'first loss',meta['first_truth_loss'],'seconds',meta['seconds'],flush=True)
                for width in widths:
                    queries=[]; scores=[]; total_work=Counter(); seconds=0.
                    for j,(cell,info) in enumerate(children):
                        pairs,metrics,meta=cell_scl(model.code,channels,cell,width,projected,truth if j==true_index else None)
                        scores.append(meta['log_mass_lower']-root.free.bit_count()*math.log(2))
                        profile=meta['visible_checks']
                        extra=next((i+1 for i,(a,b) in enumerate(zip(profile,base_profile)) if a>b),None)
                        total_work.update(meta['work']); seconds+=meta['seconds']
                        queries.append(dict(child=j,path=cell.path,old_guide=info['guide'],pairs=pairs,log_weights=(-metrics).tolist(),
                            meta=meta,first_extra_check=extra,true_pair_rank=pairs.index(truth)+1 if truth in pairs else None))
                        if j==true_index: print('true child',seed,mode,width,'first extra',extra,'loss',meta['first_truth_loss'],flush=True)
                    rank=1+sum(v>scores[true_index]+1e-9 for v in scores)
                    result['arms'][mode+str(width)]=dict(queries=queries,scores=scores,rank=rank,seconds=seconds,work=dict(total_work))
                    print('cut',seed,mode,width,'old rank',true_index+1,'new rank',rank,'seconds',seconds,flush=True)
            handle.write(json.dumps(json_safe(result),allow_nan=False)+'\n'); handle.flush()
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=len(cases)))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--widths',type=int,nargs='+',default=[128])
    parser.add_argument('--root-widths',type=int,nargs='+',default=[128,8192])
    args=parser.parse_args()
    panel(args.out,tuple(args.widths),tuple(args.root_widths))
