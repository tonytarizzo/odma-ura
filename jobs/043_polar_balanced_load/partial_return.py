"""Audit an incomplete production transfer. Keep partial estimates and figures separate from the six-load release."""
from collections import Counter
from functools import lru_cache
import json
import sys
from unittest.mock import patch

import numpy as np

import load_curve as study
import noise_replay
from grid_precision import grid_bands
from plot_load import plt, references
from receiver import paper_curve, validate


_NATIVE_RNG = np.random.default_rng


class PortableGenerator(np.random.Generator):
    def standard_normal(self, size):
        return noise_replay.standard_normal(self, size)


@lru_cache(maxsize=None)
def native_noise_hash(k, seed):
    rng = _NATIVE_RNG([671129, seed, 0])
    rng.integers(2, size=(k, 100), dtype=np.uint8)
    return paper_curve.digest(rng.standard_normal(30000))


def check_row(row, revision, k, seed, energy, alternate):
    if row['receiver_release'] != revision:
        raise ValueError('Incompatible receiver release')
    if row['source']['standard_noise_sha256'] == native_noise_hash(k, seed):
        validate(row, k, seed, energy)
    elif sys.platform != 'darwin':
        raise ValueError(f'Native noise replay differs at load {k}, seed {seed}')
    else:
        # Use the frozen validator on the original receipt, with the same generator state and alternate tail arithmetic.
        with patch.object(np.random, 'default_rng', lambda entropy: PortableGenerator(_NATIVE_RNG(entropy).bit_generator)):
            validate(row, k, seed, energy)
        alternate.add((k, seed))


def receipts(k, panel, revision, alternate):
    cells, fingerprints, observations, empty = {}, {}, set(), []
    seconds = Counter()
    geometry_times = set()
    for path in sorted((study.OUT / panel / f'k{k}').glob('s*.json')):
        if path.stat().st_size == 0:
            empty.append(str(path.relative_to(study.OUT)))
            continue
        row = study.read(path)
        seed, energy = row['seed'], row['db']
        if seed not in study.seeds(k, panel) or path != study.row_path(study.OUT, k, panel, seed, energy):
            raise ValueError(f'Unexpected row at {path}')
        check_row(row, revision, k, seed, energy, alternate)
        source = row['source']
        signature = tuple(source[key] for key in study.PAIR_HASHES)
        if signature != fingerprints.setdefault(seed, signature) or source['y_sha256'] in observations:
            raise ValueError(f'Unpaired frame or duplicate observation at {path}')
        observations.add(source['y_sha256'])
        geometry_times.add((seed, row['geometry_seconds']))
        arms = []
        for name in study.ARMS:
            arm = row['arms'][name]
            metrics = arm['metrics']
            arms.append([metrics['count_misses'], metrics['list_misses'], metrics['false_copies'], arm['with_geometry'],
                         arm['native_calls'], arm['continuation_calls']])
            seconds[name] += arm['seconds']
        cells.setdefault(energy, {})[seed] = arms
    by_energy = {}
    for energy, rows in sorted(cells.items()):
        x = np.asarray(list(rows.values()))
        by_energy[str(energy)] = dict(frames=len(rows), total_count_misses=x[:, :, 0].sum(0).astype(int).tolist(),
                                      total_list_misses=x[:, :, 1].sum(0).astype(int).tolist(),
                                      total_false_copies=x[:, :, 2].sum(0).astype(int).tolist(),
                                      seconds_with_geometry_per_frame=x[:, :, 3].mean(0).tolist(),
                                      mean_native_calls=x[:, :, 4].mean(0).tolist(), mean_continuation_calls=x[:, :, 5].mean(0).tolist())
    return cells, dict(paired_receipts=len(observations), unique_seeds=len(fingerprints), cells_by_cdb=by_energy,
                       receiver_seconds=seconds, distinct_geometry_seconds=sum(t for _, t in geometry_times), empty_files=empty)


def pilot_grid(k, cells, revision):
    history, energies = [], list(study.COARSE)
    for stage in range(1, 5):
        history = sorted(set(history).union(energies))
        if any(len(cells.get(e, {})) != study.PILOT_FRAMES for e in history):
            return None
        misses = np.array([np.asarray(list(cells[e].values()))[:, :, 0].sum(0) for e in history], dtype=int)
        energies = study.choose_grid(history, misses, k * study.PILOT_FRAMES, confirmation=stage == 4)
        expected = dict(k=k, stage=stage, receiver_release=revision, history=history, energies_cdb=energies,
                        pilot_misses=misses.tolist(), pilot_users_per_energy=study.PILOT_FRAMES*k)
        saved = study.OUT / 'plans' / f'k{k}_stage{stage}.json'
        if saved.exists() and study.read(saved) != expected:
            raise ValueError(f'Pilot grid differs from saved plan at {saved}')
    return energies


def analyze_return():
    revision = study.receiver_version()
    if study.read(study.OUT / 'release.json') != study.declaration(revision):
        raise ValueError('Unexpected study declaration')
    report = dict(status='Partial production audit. Each load identifies its returned frame count and grid verification.',
                  receiver_release=revision, loads={})
    alternate = set()
    for k in study.LOADS:
        pilot, scout = receipts(k, 'pilot', revision, alternate)
        confirm, returned = receipts(k, 'confirm', revision, alternate)
        prescribed = pilot_grid(k, pilot, revision)
        row = dict(pilot=scout, confirm=returned, frozen_grid_cdb=prescribed, observed_energies_cdb=sorted(confirm))
        report['loads'][str(k)] = row
        if prescribed is not None:
            if not set(confirm).issubset(prescribed):
                raise ValueError(f'Unexpected confirmation energy at load {k}')
            row['outstanding_receipts'] = study.CONFIRM_FRAMES*len(prescribed) - returned['paired_receipts']
        grid = prescribed if prescribed is not None else sorted(confirm)
        if len(grid) < 2:
            continue
        seeds = sorted(set(study.seeds(k, 'confirm')).intersection(*(set(confirm.get(e, {})) for e in grid)))
        row['common_complete_grid_seeds'] = len(seeds)
        if len(seeds) < 2:
            continue
        counts = np.asarray([[confirm[e][seed] for e in grid] for seed in seeds])[:, :, :, 0].astype(int)
        estimates = dict(thresholds=study.analyze(k, grid, counts), grid_precision=grid_bands(k, grid, counts))
        if len(seeds) == study.CONFIRM_FRAMES:
            row.update(estimates)
            row['threshold_scope'] = 'Verified pilot grid' if prescribed is not None else 'Received energies only'
        else:
            row['partial_frame_subset'] = dict(seeds=seeds, **estimates)
    report['independent_local_checks'] = dict(
        description='Frozen validation passed for every nonempty receipt including exact regenerated normal-noise SHA-256. '
                    'Seed, IID payload, original cross-energy pair hashes, complete actions, cost and copy metrics checked. '
                    'Pilot grid recomputed where all preceding pilot energies returned.',
        alternate_noise_backend_by_k_seed=sorted(alternate))
    return report


def render(report):
    ref = references(study.OUT)['loads']
    loads = study.LOADS
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.4, 6.7), sharex=True, gridspec_kw={'height_ratios': [2.1, 1]})
    ax.plot(loads, [ref[str(k)]['published_odma_db'] for k in loads], marker='s', mfc='white', color='#747474',
            label='Özates et al. · published')
    ax.plot(loads, [ref[str(k)]['achievability']['ebn0_db'] for k in loads], color='#454545', ls=':',
            label='Polyanskiy · sufficient energy')
    ax.plot(loads, [ref[str(k)]['genie_list_fano_db'] for k in loads], color='#999999', ls='--',
            label='Genie/list-Fano · necessary energy')
    for a, (name, color, marker) in enumerate(zip(study.ARMS, ('#006d91', '#b84822'), ('o', 'D'), strict=True)):
        label = name
        for k in loads:
            row = report['loads'][str(k)]
            if 'thresholds' not in row:
                continue
            v = row['thresholds']['arms'][name]
            x = k + (-2 if a == 0 else 2)
            if v['snr_db'] is not None:
                ax.scatter(x, v['snr_db'], color=color, marker=marker, label=label, zorder=5)
                lo, hi = row['grid_precision']['arms'][name]['grid_bootstrap_95_db']
                if lo is not None and hi is not None:
                    ax.plot([x, x], [lo, hi], color=color, lw=1.2)
            elif v['status'] in ('left_censored', 'right_censored'):
                edge = next(n for n in v['censor_bounds_db'] if n is not None)
                ax.scatter(x, edge, marker='v' if v['status'] == 'left_censored' else '^', color=color, label=label)
            else:
                continue
            label = None
    ax.set_ylabel(r'Required $E_b/N_0$ (dB)')
    ax.set_title('5% missed-copy PUPE · partial production return', loc='left', weight='bold')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    volumes = [report['loads'][str(k)]['confirm']['paired_receipts'] for k in loads]
    bars = bx.bar(loads, volumes, width=22, color='#006d91', alpha=.7)
    bx.bar_label(bars, labels=[f'{v:,}' for v in volumes], padding=4, fontsize=8)
    bx.set(ylim=(0, max(max(volumes)*1.24, 1)), ylabel='Paired observations\nreturned', xlabel='Active users', xticks=loads)
    for axis in (ax, bx):
        axis.grid(axis='y', alpha=.19)
        axis.spines[['right', 'top']].set_visible(False)
    fig.text(.12, .012, 'Points use 256 paired frames at every available energy. Whiskers include grid and frame uncertainty.',
             fontsize=8, color='#545454')
    fig.tight_layout(rect=(0, .045, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(study.OUT/f'partial_load_return.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    summary = analyze_return()
    (study.OUT / 'partial_load_return.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    render(summary)
