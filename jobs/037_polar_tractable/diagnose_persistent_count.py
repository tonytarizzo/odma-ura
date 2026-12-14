"""Frozen historical-state development test of one persistent count lower bound; no oracle receiver inputs."""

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
from framework.polar_count_feedback import support_completion
from framework.polar_persistent_count import MODES, branch, historical_candidates

SEEDS = list(range(6501, 6533)) + list(range(6601, 6633))
SOURCES = ['jobs/037_polar_tractable/diagnose_persistent_count.py', 'jobs/037_polar_tractable/rollback_frames.py',
    'framework/polar_persistent_count.py', 'framework/polar_count_feedback.py', 'framework/polar_full_pattern.py',
    'framework/polar_count_cavity.py', 'framework/polar_tractable.py', 'baselines/polar.py', 'baselines/odma_polar.py',
    'benchmarks/polar_energy_geometry.py', 'tests/polar_persistent_count_test.py', 'uv.lock', 'pyproject.toml']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    with path.open('x') as handle:
        handle.write(text)


def source_path(seed):
    root = 'polar_continued_largeB_2026-11-11/raw_confirmation' if seed < 6600 else 'polar_count_feedback_2026-11-11/main'
    return ROOT / 'results' / root / f'frame_{seed}.json'


def metrics(action, bank, labels, k):
    truth = Counter(labels)
    matches = (truth & action).total()
    return dict(misses=k-matches, false_copies=action.total()-matches, output_copies=action.total(),
                bank_misses=sum(n for w,n in truth.items() if w not in bank))


def main(out):
    started = time.perf_counter()
    design = json.loads((out / 'design.json').read_text())
    if design['seeds'] != SEEDS or design['modes'] != list(MODES):
        raise ValueError('Panel or arms differ from the frozen declaration')
    hashes = {p:digest(ROOT / p) for p in SOURCES}
    preflight = json.loads((out / 'preflight.json').read_text())
    if preflight.get('passed') is not True or hashes != preflight['source_sha256'] or digest(out / 'design.json') != preflight['design_sha256']:
        raise ValueError('Sources or design differ from preflight')
    saved_hashes = {str(source_path(seed).relative_to(ROOT)):digest(source_path(seed)) for seed in SEEDS}
    if saved_hashes != preflight['saved_frame_sha256']:
        raise ValueError('Saved development frames changed')
    for name in SOURCES:
        target = out / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
    write(out / 'source_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=hashes,
        design_sha256=digest(out / 'design.json'), preflight_sha256=digest(out / 'preflight.json'), saved_frames=saved_hashes))
    rows = []
    for seed in SEEDS:
        old = json.loads(source_path(seed).read_text())
        tick = time.perf_counter()
        model, _ = geometry(seed)
        scenario, labels = make_frame(model, seed, 0)
        reconstruction_seconds = time.perf_counter()-tick
        if (labels != old['labels'] or hashlib.sha256(scenario.y.tobytes()).hexdigest() != old['y_sha256']
                or hashlib.sha256(model.positions.tobytes()).hexdigest() != old['positions_sha256']
                or hashlib.sha256(model.amplitudes.tobytes()).hexdigest() != old['amplitudes_sha256']):
            raise AssertionError('Physical reconstruction disagrees with saved frame')
        primary = old['arms']['raw128' if seed < 6600 else 'reference']
        terminal = Counter(dict(primary['action']))
        tick = time.perf_counter()
        events = historical_candidates(scenario, Counter(dict(old['rollback_action'])), old['initial_bank'],
                                       primary['meta'], terminal)
        event = events[0] if events else None
        selection_seconds = time.perf_counter()-tick
        baseline, completion = support_completion(scenario, terminal, primary['bank'])
        arms = {}
        offset = SEEDS.index(seed) % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            tick = time.perf_counter()
            action, bank, meta = branch(scenario, event, terminal, primary['bank'], primary['meta']['queries'], mode=mode)
            wall_seconds = time.perf_counter()-tick
            arms[mode] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta, wall_seconds=wall_seconds,
                             metrics=metrics(action, bank, labels, scenario.k))
        controls = set().union(*(set(arms[mode]['bank']) for mode in MODES if mode != 'persistent'))
        retained = set(dict(arms['persistent']['action'])) & set(labels)
        exclusive = retained - set(primary['bank']) - controls
        new_retained = retained - set(primary['bank'])
        row = dict(seed=seed, frame=0, selected_event=event, eligible_events=len(events),
            reconstruction_seconds=reconstruction_seconds, selection_seconds=selection_seconds,
            baseline=dict(action=sorted(baseline.items()), metrics=metrics(baseline, primary['bank'], labels, scenario.k),
                          completion=completion), arms=arms, new_retained=sorted(new_retained),
            exclusive_retained=sorted(exclusive), y_sha256=old['y_sha256'])
        write(out / f'frame_{seed}.json', row)
        rows.append(row)
        print(json.dumps(dict(seed=seed, eligible=bool(event), exclusive=len(exclusive),
            misses={a:r['metrics']['misses'] for a,r in arms.items()}, elapsed_seconds=time.perf_counter()-started)), flush=True)
    totals = {mode:{key:sum(r['arms'][mode]['metrics'][key] for r in rows)
                         for key in ('misses','false_copies','output_copies','bank_misses')} for mode in MODES}
    baseline = {key:sum(r['baseline']['metrics'][key] for r in rows) for key in totals['persistent']}
    exclusive_frames = [r['seed'] for r in rows if r['exclusive_retained']]
    exclusive_count = len(set().union(*(set(r['exclusive_retained']) for r in rows)))
    complete = all(a['meta']['complete'] for r in rows for a in r['arms'].values())
    caps = all(a['metrics']['output_copies'] <= 100 for r in rows for a in r['arms'].values())
    gates = dict(exclusive_discovery=exclusive_count >= 2 and len(exclusive_frames) >= 2,
        count_improvement=totals['persistent']['misses'] <= baseline['misses']-2
            and all(totals['persistent']['misses'] <= totals[m]['misses']-2 for m in MODES if m != 'persistent'),
        complete=complete, count_caps=caps)
    unchanged = hashes == {p:digest(ROOT / p) for p in SOURCES}
    if not unchanged:
        raise AssertionError('Executed sources changed during the run')
    result = dict(scope=design['scope'], frames=len(rows), eligible_frames=sum(r['selected_event'] is not None for r in rows),
        baseline=baseline, totals=totals, exclusive_retained=exclusive_count, exclusive_frames=exclusive_frames,
        gates=gates, advance=all(gates.values()), source_unchanged=unchanged,
        supplemental_seconds={m:sum(r['arms'][m]['wall_seconds']+r['selection_seconds'] for r in rows) for m in MODES},
        frame_miss_deltas={m:[r['arms'][m]['metrics']['misses']-r['baseline']['metrics']['misses'] for r in rows] for m in MODES},
        elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    write(out / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
