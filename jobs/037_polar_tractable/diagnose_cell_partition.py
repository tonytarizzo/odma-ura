"""Independent importance estimates of mass omitted by affine-cell SCL lists; frozen-cut diagnostic only."""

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

from diagnose_cell_likelihood import ROOT, affine_sample, frozen_cut, load_case
from framework.polar_tractable import bits


def truth_witnesses(source, lists):
    """Post-hoc missing-term witnesses on B100 true children; never supplied to receiver decisions."""
    records = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    output = dict(scope='Oracle evaluation of missing terms in a fixed Gaussian-outside surrogate, not receiver performance.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), records=[])
    for line in (lists / 'cuts.jsonl').read_text().splitlines():
        row = json.loads(line)
        record = next(r for r in records if (r['seed'], r['snr'], r['frame']) == (row['seed'], row['snr'], row['frame'])
                      and r['split'] == 'isolate' and not r['oracle'])
        scenario, labels = load_case(record, large=True)
        cells, states, _, _, _ = frozen_cut(scenario, record)
        state, model = states[row['true_index']], scenario.model
        for width, arm in row['arms'].items():
            for query in (q for q in arm['queries'] if q['child'] == row['true_index']):
                group = query.get('cells', [query['cell']])
                p = cells[group[0]].patterns[0]
                positions, amplitudes = model.positions[p], model.amplitudes[p]
                residual, variance, words = scenario.y - state.mean, state.variance.copy(), []
                for i in group:
                    indices, mu, var = cells[i].moments(model)
                    residual[indices] += mu
                    variance[indices] -= var
                    matches = [w for w in labels if cells[i].contains(model, w)]
                    if len(matches) != 1:
                        raise ValueError('This witness requires exactly one true copy in each queried cell')
                    words.append(matches[0])
                variance = np.maximum(variance, scenario.noise_var)
                if len(group) == 1:
                    llr = 2 * amplitudes * residual[positions] / variance[positions]
                    signs = 1 - 2 * model.code.encode(bits(model.split(words[0])[1], model.b)).astype(int)
                    log_mass = float(-np.logaddexp(0., -llr * signs).sum())
                    included = words[0] in query['words']
                else:
                    sums = np.array([2., 0., 0., -2.])
                    channel = ((amplitudes * residual[positions])[:, None] * sums
                               - .5 * amplitudes[:, None] ** 2 * sums ** 2) / variance[positions, None]
                    channel -= logsumexp(channel, axis=1, keepdims=True)
                    coded = model.code.encode(np.array([bits(model.split(w)[1], model.b) for w in words]))
                    indices = (coded[0] << 1) | coded[1]
                    log_mass = float(channel[np.arange(model.code.n), indices].sum())
                    included = words in query['pairs']
                result = dict(seed=row['seed'], frame=row['frame'], width=width, cells=group, truth_in_list=included,
                    truth_minus_total_list_log_mass=log_mass - query['log_mass_lower'],
                    truth_above_list_leaves=sum(log_mass > x + 1e-9 for x in query['leaf_log_mass']),
                    list_size=len(query['leaf_log_mass']))
                if len(group) == 2:
                    result['true_difference_in_list'] = (words[0] ^ words[1]) in {a ^ b for a, b in query['pairs']}
                output['records'].append(result)
    target = lists / 'truth_witnesses.json'
    if target.exists():
        raise FileExistsError(target)
    shutil.copy2(Path(__file__), lists / 'truth_witness_source.py')
    target.write_text(json.dumps(output, indent=2) + '\n')
    print(lists.name, len(output['records']), 'truth-witness records', flush=True)


def panel(source, lists, out, samples=1024, replicates=4, width=512):
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    cuts = [json.loads(line) for line in (lists / 'cuts.jsonl').read_text().splitlines()]
    files = [Path(__file__), Path(__file__).with_name('diagnose_cell_likelihood.py'),
             ROOT / 'tests/polar_cell_likelihood_test.py']
    design = dict(stage='Post-hoc test of omitted-list mass after large first-loss lower-score rescue.',
        samples=samples, replicates=replicates, list_width=width, random_seed=55105,
        estimator='Exact listed channel mass plus independent SC importance estimate of its complement.',
        scope='Unbiased conditional mixture estimate; Gaussian outside remains; finite sampling precision is not presumed.',
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        cuts_sha256=hashlib.sha256((lists / 'cuts.jsonl').read_bytes()).hexdigest())
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    (out / 'sources').mkdir()
    for path in files:
        shutil.copy2(path, out / 'sources' / path.name)
    with (out / 'estimates.jsonl').open('x') as handle:
        for cut in cuts:
            record = next(r for r in records if (r['seed'], r['snr'], r['frame']) == (cut['seed'], cut['snr'], cut['frame'])
                          and r['split'] == 'isolate' and not r['oracle'])
            scenario, _ = load_case(record, large=True)
            cells, states, focus, trace, _ = frozen_cut(scenario, record)
            assert trace == cut['trace'] and len(states) == cut['children']
            model, inputs = scenario.model, {}
            for query in cut['arms'][str(width)]['queries']:
                j, i = query['child'], query['cell']
                state, cell = states[j], cells[i]
                p = cell.patterns[0]
                indices, mu, var = cell.moments(model)
                residual, variance = scenario.y - state.mean, state.variance.copy()
                residual[indices] += mu
                variance[indices] -= var
                variance = np.maximum(variance, scenario.noise_var)
                llr = 2 * model.amplitudes[p] * residual[model.positions[p]] / variance[model.positions[p]]
                inputs[j, i] = (llr, query)
            for replicate in range(replicates):
                rng = np.random.default_rng(np.random.SeedSequence([55105, replicate, cut['seed'], cut['frame']]))
                started, scores, statistics, queries = time.perf_counter(), [], Counter(), []
                for j, state in enumerate(states):
                    occupied = [i for i in focus if state.counts.get(i, 0)]
                    total = sum(state.counts[i] for i in occupied)
                    terms = []
                    for i in occupied:
                        llr, listed = inputs[j, i]
                        cell, p = cells[i], cells[i].patterns[0]
                        payloads, _, log_ratio, work = affine_sample(model.code, llr, cell.path, samples, rng)
                        statistics.update(work)
                        ids = [model.word(p, v) for v in payloads]
                        pool = set(listed['words'])
                        outside = np.array([w not in pool for w in ids])
                        weights = log_ratio[outside]
                        tail = float(logsumexp(weights) - math.log(samples)) if len(weights) else -math.inf
                        mass = float(np.logaddexp(listed['log_mass_lower'], tail))
                        value = listed['log_normalizer'] + mass
                        terms.append(math.log(state.counts[i] / total) + value)
                        ess = float(np.exp(2 * logsumexp(weights) - logsumexp(2 * weights))) if len(weights) else 0.
                        queries.append(dict(child=j, cell=i, samples=samples, distinct_words=len(set(ids)),
                            listed_draws=int((~outside).sum()), omitted_effective_sample_size=ess,
                            log_tail_estimate=tail if len(weights) else None, log_mass_estimate=mass,
                            listed_fraction=float(np.exp(listed['log_mass_lower'] - mass)),
                            maximum_log_weight=float(log_ratio.max())))
                    scores.append(float(logsumexp(terms)) if terms else state.score)
                scores = np.array(scores)
                row = dict(seed=cut['seed'], frame=cut['frame'], replicate=replicate, samples_per_query=samples,
                    rank=int(1 + np.count_nonzero(scores > scores[cut['true_index']] + 1e-9)), scores=scores.tolist(),
                    seconds=time.perf_counter() - started, work=dict(statistics), queries=queries,
                    precision_certified=False, gaussian_outside=True)
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
                ess = [q['omitted_effective_sample_size'] for q in queries]
                print({k: row[k] for k in ('seed', 'frame', 'replicate', 'rank', 'seconds')},
                      dict(queries=len(queries), median_omitted_ess=float(np.median(ess)), minimum_omitted_ess=min(ess)), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(records=len(cuts) * replicates, status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--lists', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=1024)
    parser.add_argument('--replicates', type=int, default=4)
    parser.add_argument('--width', type=int, default=512)
    args = parser.parse_args()
    if args.samples < 1 or args.replicates < 1:
        raise ValueError('Require positive sample and replicate counts')
    panel(args.source, args.lists, args.out, args.samples, args.replicates, args.width)
