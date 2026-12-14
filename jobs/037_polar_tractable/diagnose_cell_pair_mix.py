"""Bounded recombination of frozen receiver-generated single and paired lists; no new decoding calls."""

from collections import Counter
import argparse
import hashlib
import itertools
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
from framework.polar_tractable import bits
from diagnose_cell_likelihood import frozen_cut, load_case
from diagnose_cell_pair_bp import normalize


def recombine(pairs, first_seeds, second_seeds, *, same_cell=False):
    result = set(map(tuple, pairs))
    left, right = {p[0] for p in result}, {p[1] for p in result}
    if same_cell:
        left, right = left | right, left | right
    result.update(itertools.product(first_seeds, second_seeds))
    result.update(itertools.product(first_seeds, right))
    result.update(itertools.product(left, second_seeds))
    if same_cell:
        result |= {(second, first) for first, second in result}
    return sorted(result)


def panel(source, joint, singles, out, *, large=False, seeds=2, single_width=None):
    if seeds < 1:
        raise ValueError('Require a positive fixed seed count')
    out.mkdir(parents=True, exist_ok=False)
    single_width = single_width or (512 if large else 128)
    records = list(map(json.loads, (source / 'frames.jsonl').read_text().splitlines()))
    cuts = list(map(json.loads, (joint / 'cuts.jsonl').read_text().splitlines()))
    one_cuts = list(map(json.loads, (singles / 'cuts.jsonl').read_text().splitlines()))
    files = [Path(__file__), ROOT / 'tests/polar_cell_pair_bp_test.py', Path(__file__).with_name('diagnose_cell_likelihood.py')]
    design = dict(scope='Exploratory post-pair-BP recombination, fixed receiver list seeds; no truth in proposals',
                  seed_count=seeds, single_width=single_width, no_new_decoder_queries=True, not_a_complete_receiver=True,
                  reused_discovery_costs=True, inputs_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (joint / 'cuts.jsonl', singles / 'cuts.jsonl', source / 'frames.jsonl')},
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n'); (out / 'sources').mkdir()
    for file in files:
        shutil.copy2(file, out / 'sources' / file.name)
    with (out / 'cuts.jsonl').open('x') as handle:
        for cut in cuts:
            key = cut['seed'], cut['snr'], cut['frame']
            record = next(r for r in records if (r['seed'], r['snr'], r['frame']) == key and r['split'] == 'isolate' and not r['oracle'])
            one = next(r for r in one_cuts if (r['seed'], r['snr'], r['frame']) == key)
            assert cut['y_sha256'] == one['y_sha256']
            one_queries = {(q['child'], q['cell']): q for q in one['arms'][str(single_width)]['queries']}
            scenario, truth = load_case(record, large)
            cells, states, focus, trace, extraction = frozen_cut(scenario, record)
            assert trace == one['trace'] and hashlib.sha256(scenario.y.tobytes()).hexdigest() == cut['y_sha256']
            model = scenario.model
            mapping = [('baseline_mix', 'baseline'), ('wide_mix', 'wide_union')]
            if any('bp_union' in q.get('pools', {}) for q in cut['queries']):
                mapping.insert(1, ('bp_mix', 'bp_union'))
            arms = ('single_seed', *(a for a, _ in mapping))
            terms = {a: [[] for _ in states] for a in arms}; costs = Counter()
            result = dict(seed=key[0], snr=key[1], frame=key[2], y_sha256=cut['y_sha256'], true_index=cut['true_index'],
                          children=len(states), extraction_seconds=extraction, queries=[], arms={})
            start = time.perf_counter()
            for query in cut['queries']:
                j, group = query['child'], query['cells']; state = states[j]
                total = sum(state.counts.get(i, 0) for i in focus)
                if len(group) == 1:
                    # The existing pair panel uses one-copy SCL128 when fewer than two focus copies remain.
                    original = next(q for q in one['arms']['128']['queries'] if q['child'] == j and q['cell'] == group[0])
                    for arm in arms:
                        terms[arm][j].append(math.log(state.counts[group[0]] / total) + original['log_normalizer'] + original['log_mass_lower'])
                    result['queries'].append(dict(child=j, cells=group, reused_one_copy=True)); continue
                tick = time.perf_counter()
                selected = [cells[i] for i in group]; p = selected[0].patterns[0]
                residual, variance = scenario.y - state.mean, state.variance.copy()
                for cell in selected:
                    indices, mu, var = cell.moments(model); residual[indices] += mu; variance[indices] -= var
                if np.min(variance) < scenario.noise_var * (1 - 1e-9):
                    raise AssertionError('Pair removal fell below physical noise')
                variance = np.maximum(variance, scenario.noise_var)
                positions, amplitudes = model.positions[p], model.amplitudes[p]; sums = np.array([2., 0., 0., -2.])
                channels = (amplitudes[:, None] * residual[positions, None] * sums
                            - .5 * amplitudes[:, None] ** 2 * sums ** 2) / variance[positions, None]
                channel = normalize(channels)
                free_bits = sum(cell.free.bit_count() for cell in selected)
                constant = (state.log_prior - .5 * np.sum(np.log(variance) + residual ** 2 / variance)
                            + logsumexp(channels, axis=1).sum() - free_bits * math.log(2))
                weight = state.counts[group[0]] * (state.counts[group[1]] - int(group[0] == group[1])) / (total * (total - 1))
                weight *= 1 if group[0] == group[1] else 2
                selected_seeds = [one_queries[(j, i)]['words'][:seeds] for i in group]
                pools = {'single_seed': list(itertools.product(*selected_seeds))}
                for target, source_arm in mapping:
                    pools[target] = recombine(query['pools'][source_arm]['pairs'], *selected_seeds, same_cell=group[0] == group[1])
                costs['context_and_mix_seconds'] += time.perf_counter() - tick
                row = dict(child=j, cells=group, seeds=selected_seeds, pools={})
                for arm, pairs in pools.items():
                    tick = time.perf_counter()
                    if any(not cell.contains(model, word) for pair in pairs for cell, word in zip(selected, pair)):
                        raise AssertionError('Recombination left its affine cells')
                    payloads = np.array([[bits(model.split(w)[1], model.b) for w in pair] for pair in pairs])
                    encoded = model.code.encode(payloads); values = (encoded[:, 0] << 1) | encoded[:, 1]
                    leaf = channel[np.arange(model.code.n)[None], values].sum(1)
                    order = np.argsort(-leaf, kind='stable'); mass = float(logsumexp(leaf))
                    true_indices = [t for t, pair in enumerate(pairs) if not (Counter(pair) - Counter(truth))]
                    true_ranks = [int(1 + np.count_nonzero(leaf > leaf[t] + 1e-9)) for t in true_indices]
                    row['pools'][arm] = dict(pairs=pairs, log_mass=mass, best_log_leaf=float(leaf.max()),
                         true_pairs=[pairs[t] for t in true_indices], true_pair_ranks=true_ranks,
                         top_pairs=[pairs[t] for t in order[:32]])
                    terms[arm][j].append(math.log(weight) + constant + mass)
                    costs[arm + '_scoring_seconds'] += time.perf_counter() - tick; costs[arm + '_encoded_pairs'] += len(pairs)
                result['queries'].append(row)
            for arm, values in terms.items():
                scores = [float(logsumexp(v)) if v else states[j].score for j, v in enumerate(values)]
                result['arms'][arm] = dict(scores=scores, rank=1 + sum(v > scores[cut['true_index']] + 1e-9 for v in scores))
            result['costs'] = dict(costs, total_pass_seconds=time.perf_counter() - start)
            handle.write(json.dumps(result, allow_nan=False) + '\n'); handle.flush()
            print('cut', key, {a:v['rank'] for a,v in result['arms'].items()}, flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(records=len(cuts), status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--joint', type=Path, required=True)
    parser.add_argument('--singles', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--seeds', type=int, default=2)
    parser.add_argument('--single-width', type=int)
    args = parser.parse_args()
    panel(args.source, args.joint, args.singles, args.out, large=args.large, seeds=args.seeds, single_width=args.single_width)
