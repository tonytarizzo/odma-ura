"""Post-hoc paired comparison of Job 039 strict count growth and the Job 042 catalogue receivers."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paper_curve_extension import OUT, ROOT, check, file_for, release
from paper_curve import CURVE_DB, CURVE_SEEDS, ENDPOINTS
from paper_curve_analysis import crossing_analysis


def compare_load(k, summary, decoder, revision):
    seeds, grid = CURVE_SEEDS[k], CURVE_DB[k]
    receivers = [decoder, 'DEC-39'] if k == 100 else [decoder]
    arms = ['count_growth', 'count_growth_magnitude', *receivers]
    misses = np.empty((len(seeds), len(grid), len(arms)), dtype=int)
    different_actions = 0
    for i, seed in enumerate(seeds):
        for j, db in enumerate(grid):
            key = (k, seed, db)
            path = file_for(key)
            frame = json.loads(path.read_bytes())
            check(frame, key, decoder, revision)
            saved = Path('curve') / path.name
            contents = (ROOT / 'jobs/039_polar_paper/results' / saved).read_bytes()
            if hashlib.sha256(contents).hexdigest() != summary['record_sha256'][str(saved)]:
                raise ValueError(f'Incorrect Job 039 record hash on {key}')
            old = json.loads(contents)
            if old['release'] != summary['release'] or old['key'] != ['curve', *key]:
                raise ValueError(f'Incorrect Job 039 case or release on {key}')
            old = old['data']
            if old['source'] != frame['source'] or old['labels'] != frame['labels']:
                raise ValueError(f'Different physical observation or messages on {key}')
            native = old['endpoints']['native']
            if any(native[field] != frame['arms']['native'][field] for field in ('action', 'metrics')):
                raise ValueError(f'Different native count action or metrics on {key}')
            growth = old['endpoints']['growth']
            different_actions += growth['action'] != frame['arms']['original']['action']
            rows = [growth, old['terminal_magnitude'], *(frame['arms'][name] for name in receivers)]
            misses[i,j] = [row['metrics']['count_misses'] for row in rows]

    bootstrap_seed = 11729 + k
    weights = np.random.default_rng(bootstrap_seed).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=5000)
    draws = np.einsum('bi,ija->bja', weights, misses)
    observed = misses.sum(axis=0)
    crossings, contrasts = {}, {}
    for index, receiver in enumerate(receivers, 2):
        cols = [0, 1, index]
        estimate = crossing_analysis(observed[:,cols], draws[:,:,cols], np.asarray(grid) / 100, k, len(seeds))
        for field, col in zip(ENDPOINTS, cols, strict=True):
            crossings[arms[col]] = estimate['thresholds'][field]
        for field, baseline in zip(ENDPOINTS[:2], arms[:2], strict=True):
            result = estimate['required_energy_contrasts'][f'{field}_minus_{ENDPOINTS[2]}'].copy()
            if receiver == 'DEC-39':
                result.pop('bonferroni_two_loads_97_5_db', None)
            contrasts[f'{baseline}_minus_{receiver}'] = result
    return dict(paired_observations=len(seeds)*len(grid), independent_geometries=len(seeds), bootstrap_seed=bootstrap_seed,
                identical_source_label_native_actions=len(seeds)*len(grid), different_count_growth_vs_default=different_actions,
                crossings=crossings, paired_energy_saved_db=contrasts)


def main():
    decoder, revision = release()
    summary = json.loads((ROOT / 'jobs/039_polar_paper/results/summary.json').read_bytes())
    pinned = json.loads((Path(__file__).parent / 'curve_inputs.json').read_bytes())['039_release']
    if summary['release'] != pinned:
        raise ValueError('Job 039 results differ from the release used in Job 042')
    report = dict(job039_release=pinned, job042_release=revision, metric='5% missed-copy PUPE', post_hoc=True,
                  method='Job 039 measured-bracket crossing, 5000 multinomial whole-geometry draws shared over energies and receivers',
                  loads={k:compare_load(k, summary, decoder, revision) for k in (50, 100)})
    path = OUT / 'cross_job_curve.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(path)


if __name__ == '__main__':
    main()
