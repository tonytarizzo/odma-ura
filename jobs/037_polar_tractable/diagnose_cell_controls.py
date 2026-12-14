"""Post-hoc local controls for the grouped beam's first pattern-allocation loss; no scalable full-covariance claim."""

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

from diagnose_cell_beam import ROOT, gaussian_score, known_pattern_word_control, run
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario


def full_score(y, mean, covariance, prior):
    factor = cho_factor(covariance, lower=True)
    residual = y - mean
    return float(prior - np.log(np.diag(factor[0])).sum() - residual @ cho_solve(factor, residual) / 2)


def controls(source, out):
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (source / 'frames.jsonl').read_text().splitlines()]
    selected = [r for r in records if r['split'] == 'balanced' and not r['oracle']]
    files = [Path(__file__), Path(__file__).with_name('diagnose_cell_beam.py')]
    design = dict(stage='Post-hoc after all four balanced-group arms lost true pattern counts at cuts 3/4.',
                  comparison='Full versus diagonal covariance on identical children; oracle whole-word control.',
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  inputs_sha256=hashlib.sha256((source / 'frames.jsonl').read_bytes()).hexdigest())
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    for path in files:
        shutil.copy2(path, out / path.name)
    rows = []
    for record in selected:
        seed, snr, frame = record['seed'], record['snr'], record['frame']
        folder = ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}'
        with np.load(folder / 'encoder.npz') as data:
            model = PolarModel(PolarCode(6, 32, 8), data['positions'], data['amplitudes'], 256)
        with np.load(folder / f'inputs/iid_K26_EbN0{snr}.npz') as data:
            labels = list(map(int, data['message_ids'][frame]))
            s = PolarScenario(model, data['y'][frame].copy(), 26, float(data['noise_var']))
        assert hashlib.sha256(s.y.tobytes()).hexdigest() == record['y_sha256']
        snapshots = []
        def observe(step, cells, states, trace):
            snapshots.append((dict(cells), list(states), dict(trace)))
        run(s, max_refinements=record['first_truth_loss']['step'], observer=observe)
        old_cells, parents, _ = snapshots[-2]
        trace = snapshots[-1][2]
        old_id, (left, right) = trace['parent_id'], trace['child_ids']
        children, rho = old_cells[old_id].split(trace['character'])
        cells = {**old_cells, left: children[0], right: children[1]}
        stats = {i: cell.moments(model, full=True) for i, cell in cells.items()}
        truth = Counter()
        for word in labels:
            matches = [i for i, cell in cells.items() if i != old_id and cell.contains(model, word)]
            assert len(matches) == 1
            truth[matches[0]] += 1
        scores, exact_scores, truth_flags, gaps = [], [], [], {}
        tick = time.perf_counter()
        for parent in parents:
            m = parent.counts.get(old_id, 0)
            covariance = s.noise_var * np.eye(model.n) + sum((c * stats[i][1] for i, c in parent.counts.items()), np.zeros((model.n, model.n)))
            local_diagonal, local_full, true_parent = [], [], False
            for t in range(m + 1):
                prior = parent.log_prior
                counts = {i: c for i, c in parent.counts.items() if i != old_id}
                if m:
                    prior += math.lgamma(m + 1) - math.lgamma(t + 1) - math.lgamma(m - t + 1) + t * math.log(rho) + (m - t) * math.log1p(-rho)
                    if t:
                        counts[left] = t
                    if m - t:
                        counts[right] = m - t
                mu = parent.mean + t * stats[left][0] + (m - t) * stats[right][0] - m * stats[old_id][0]
                cov = covariance + t * stats[left][1] + (m - t) * stats[right][1] - m * stats[old_id][1]
                diagonal = gaussian_score(s.y, mu, np.diag(cov), prior)
                full = full_score(s.y, mu, cov, prior)
                scores.append(diagonal); exact_scores.append(full); truth_flags.append(counts == truth)
                local_diagonal.append(diagonal); local_full.append(full)
                true_parent |= counts == truth
            if true_parent:
                gaps = dict(diagonal=float(logsumexp(local_diagonal) - parent.score),
                            full=float(logsumexp(local_full) - full_score(s.y, parent.mean, covariance, parent.log_prior)))
        assert sum(truth_flags) == 1
        j = truth_flags.index(True)
        ranks = dict(diagonal=1 + sum(x > scores[j] + 1e-9 for x in scores),
                     full=1 + sum(x > exact_scores[j] + 1e-9 for x in exact_scores))
        covariance_seconds = time.perf_counter() - tick
        supplied = Counter(model.split(w)[0] for w in labels)
        counts, word_meta = known_pattern_word_control(s, supplied)
        misses = s.k - sum(min(counts.get(w, 0), c) for w, c in Counter(labels).items())
        row = dict(seed=seed, snr=snr, frame=frame, cut=trace['step'], children=len(scores), true_child_ranks=ranks,
                   truth_parent_refinement_log_gap=gaps, full_covariance_seconds=covariance_seconds,
                   known_pattern_word_misses=misses, known_pattern_word_meta=word_meta)
        rows.append(row)
        print(row, flush=True)
        (out / 'controls.json').write_text(json.dumps(rows, indent=2) + '\n')
    (out / 'complete.json').write_text(json.dumps(dict(records=len(rows), status='finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    controls(args.source, args.out)
