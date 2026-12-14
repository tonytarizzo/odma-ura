"""Saved64 development of direct current-residual allocation under an unchanged raw128 budget."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rollback_frames import geometry, make_frame
from framework.polar_count_feedback import continue_feedback, support_completion
from framework.polar_dynamic_schedule import continue_dynamic

BASE = ROOT / 'results/polar_dec35_exploration_2026-11-11/scheduling'
SEEDS = list(range(6501, 6533)) + list(range(6601, 6633))
MODES = ('static', 'dynamic')
SOURCES = ['jobs/037_polar_tractable/diagnose_dynamic_schedule.py', 'jobs/037_polar_tractable/rollback_frames.py',
    'framework/polar_dynamic_schedule.py', 'tests/polar_dynamic_schedule_test.py',
    'tests/polar_dynamic_schedule_driver_test.py', 'framework/polar_count_feedback.py',
    'framework/polar_count_cavity.py', 'framework/polar_full_pattern.py', 'framework/polar_tractable.py',
    'baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py', 'uv.lock', 'pyproject.toml']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def source_path(seed):
    folder = 'polar_continued_largeB_2026-11-11/raw_confirmation' if seed < 6600 else 'polar_count_feedback_2026-11-11/main'
    return ROOT / 'results' / folder / f'frame_{seed}.json'


def current_hashes():
    return dict(source_sha256={name: digest(ROOT / name) for name in SOURCES},
        saved_frame_sha256={str(source_path(seed).relative_to(ROOT)): digest(source_path(seed)) for seed in SEEDS},
        design_sha256=digest(BASE / 'development_design.json'),
        shadow_sha256=digest(BASE / 'shadow_main/summary.json'))


def metrics(action, bank, labels, k):
    truth = Counter(labels)
    matches = (truth & action).total()
    return dict(misses=k-matches, false_copies=action.total()-matches, output_copies=action.total(),
        bank_misses=sum(count for word, count in truth.items() if word not in bank))


def verify_static(arm, saved):
    old = saved['arms']['raw128' if saved['seed'] < 6600 else 'reference']
    new, prior = json.loads(json.dumps(arm['meta'])), old['meta']
    assert [list(pair) for pair in arm['cancellation_action']] == old['action'] and arm['bank'] == old['bank']
    for key in ('initial_refit_action', 'complete', 'stop', 'sweep_cap_with_new_ids', 'sweeps'):
        assert new[key] == prior[key]
    assert new['initial_refit']['moves'] == prior['initial_refit']['moves']
    assert len(new['queries']) == len(prior['queries']) and len(new['refits']) == len(prior['refits'])
    keys = ('query', 'sweep', 'pattern', 'list_size', 'context', 'restored', 'outside_count', 'pending', 'variance',
            'pre_action_sha256', 'llr_sha256', 'ids', 'new_ids', 'refit_index')
    assert all(all(a[key] == b[key] for key in keys) for a, b in zip(new['queries'], prior['queries'], strict=True))
    for a, b in zip(new['refits'], prior['refits'], strict=True):
        assert a['query'] == b['query'] and a['new_ids'] == b['new_ids'] and a['meta']['moves'] == b['meta']['moves']


def run_arm(scenario, initial, ids, mode):
    started = time.perf_counter()
    if mode == 'static':
        cancellation, bank, meta = continue_feedback(scenario, initial, ids, memoize=True)
    elif mode == 'dynamic':
        cancellation, bank, meta = continue_dynamic(scenario, initial, ids)
    else:
        raise ValueError('Require a frozen arm')
    tick = time.perf_counter()
    action, completion = support_completion(scenario, cancellation, bank)
    completion_seconds = time.perf_counter()-tick
    return dict(action=sorted(action.items()), cancellation_action=sorted(cancellation.items()), bank=sorted(bank),
        meta=meta, completion=completion, completion_wall_seconds=completion_seconds,
        wall_seconds=time.perf_counter()-started)


def summarize(rows):
    if [row['seed'] for row in rows] != SEEDS:
        raise ValueError('Require the complete fixed64-frame panel in saved order')
    totals = {mode: {key: sum(row['arms'][mode]['metrics'][key] for row in rows)
        for key in ('misses', 'false_copies', 'output_copies', 'bank_misses')} for mode in MODES}
    gains = [row['arms']['static']['metrics']['misses']-row['arms']['dynamic']['metrics']['misses'] for row in rows]
    exclusive = set().union(*(set(row['exclusive_retained']) for row in rows))
    frames = [row['seed'] for row in rows if row['exclusive_retained']]
    complete = all(row['arms'][mode]['meta']['complete'] for row in rows for mode in MODES)
    fits = all(fit['converged'] for row in rows for mode in MODES for fit in
        [row['arms'][mode]['meta']['initial_refit'], *[r['meta'] for r in row['arms'][mode]['meta']['refits']]])
    counters = all(len(a['meta']['queries']) == a['meta']['actual_scl_calls']+a['meta']['cache_hits']
        and a['meta']['cache_hits'] == sum(q['cache_hit'] for q in a['meta']['queries'])
        for row in rows for a in row['arms'].values())
    if not counters:
        raise ValueError('Inconsistent logical/actual/cache counters')
    gates = dict(exclusive_IDs=len(exclusive) >= 2, exclusive_frames=len(frames) >= 2,
        net_miss_gain=sum(gains) >= 2, net_without_best_frame=sum(gains)-max(gains) >= 1,
        all64_complete=complete, all_fits_converged=fits,
        count_caps=all(row['arms'][mode]['metrics']['output_copies'] <= 100 for row in rows for mode in MODES))
    return dict(frames=len(rows), totals=totals, exclusive_retained=sorted(exclusive), exclusive_frames=frames,
        gates=gates, advance=all(gates.values()), net_misses_saved=sum(gains), largest_frame_gain=max(gains),
        net_without_best_frame=sum(gains)-max(gains), maximum_frame_regression=max(0, -min(gains)),
        better_frames=sum(g > 0 for g in gains), worse_frames=sum(g < 0 for g in gains), tied_frames=gains.count(0),
        new_continuation_wall_seconds={m:sum(row['arms'][m]['wall_seconds'] for row in rows) for m in MODES},
        new_geometry_seconds=sum(row['geometry_seconds'] for row in rows),
        historical_paid_initialization_seconds=sum(row['paid_initialization_seconds'] for row in rows),
        mixed_time_standalone_estimate={m:sum(row['arms'][m]['wall_seconds']+row['geometry_seconds']
            +row['paid_initialization_seconds'] for row in rows) for m in MODES},
        logical_queries={m:sum(len(row['arms'][m]['meta']['queries']) for row in rows) for m in MODES},
        actual_scl_calls={m:sum(row['arms'][m]['meta']['actual_scl_calls'] for row in rows) for m in MODES},
        cache_hits={m:sum(row['arms'][m]['meta']['cache_hits'] for row in rows) for m in MODES},
        ranking_seconds={m:sum(row['arms'][m]['meta']['ranking_seconds'] for row in rows) for m in MODES},
        scope='Old-frame development from shared paid initialization. Mixed-time estimates are not newly measured '
              'complete-receiver runtimes. Advancement requires separate fresh complete-receiver confirmation.')


def main(out, preflight_path=None):
    started = time.perf_counter()
    design = json.loads((BASE / 'development_design.json').read_text())
    preflight_path = preflight_path or BASE / 'development_preflight.json'
    preflight = json.loads(preflight_path.read_text())
    hashes = current_hashes()
    if preflight.get('passed') is not True or any(preflight[key] != value for key, value in hashes.items()):
        raise ValueError('Require independently reviewed unchanged source, design, shadow and input hashes')
    if design['panel']['seeds'] != SEEDS or design['gates']['minimum_total_misses_saved_vs_static'] != 2:
        raise ValueError('Frozen panel or gate differs')
    shadow = json.loads((BASE / 'shadow_main/summary.json').read_text())
    if not shadow['passed'] or not shadow['opportunity_gate']:
        raise ValueError('Verified shadow opportunity gate required')
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    write(out / 'source_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), **hashes,
        preflight_sha256=digest(preflight_path), preflight_path=str(preflight_path.relative_to(ROOT))))
    for name in SOURCES:
        destination = out / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    rows = []
    for index, seed in enumerate(SEEDS):
        saved = json.loads(source_path(seed).read_text())
        tick = time.perf_counter()
        model, _ = geometry(seed)
        geometry_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter()-tick
        for name, data in [('positions_sha256', model.positions), ('amplitudes_sha256', model.amplitudes), ('y_sha256', scenario.y)]:
            assert hashlib.sha256(data.tobytes()).hexdigest() == saved[name]
        assert labels == saved['labels']
        initial, bank = Counter(dict(saved['rollback_action'])), set(saved['initial_bank'])
        arms = {}
        order = MODES if index % 2 == 0 else tuple(reversed(MODES))
        for mode in order:
            arms[mode] = run_arm(scenario, initial, bank, mode)
        verify_static(arms['static'], saved)
        for mode, arm in arms.items():
            arm['metrics'] = metrics(Counter(dict(arm['action'])), arm['bank'], labels, scenario.k)
            arm['cancellation_metrics'] = metrics(Counter(dict(arm['cancellation_action'])), arm['bank'], labels, scenario.k)
        retained = set(dict(arms['dynamic']['action'])) & set(labels)
        paid = (saved['native_wall_seconds']+saved['rollback_wall_seconds'] if seed < 6600
                else saved['initialization_seconds'])
        row = dict(seed=seed, frame=0, arms=arms, order=list(order), geometry_seconds=geometry_seconds,
            source_seconds=source_seconds, paid_initialization_seconds=paid,
            exclusive_retained=sorted(retained-set(arms['static']['bank'])), static_trace_matches_original=True)
        rows.append(row)
        write(out / f'frame_{seed}.json', row)
        print(json.dumps(dict(seed=seed, misses={m:arms[m]['metrics']['misses'] for m in MODES},
            exclusive=len(row['exclusive_retained']), elapsed_seconds=time.perf_counter()-started)), flush=True)
    assert current_hashes() == hashes
    result = summarize(rows)
    result.update(elapsed_seconds=time.perf_counter()-started, sources_and_inputs_unchanged=True,
        source_freeze_sha256=digest(out / 'source_freeze.json'),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    write(out / 'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', type=Path)
    args = parser.parse_args()
    main(args.out, args.preflight.resolve() if args.preflight is not None else None)
