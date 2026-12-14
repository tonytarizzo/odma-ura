"""Fresh complete-receiver test of independent terminal coverage and wider-list proposal windows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rollback_frames import geometry, make_frame
from framework.polar_native_rate_zero import run as primary_receiver
from framework.polar_terminal_rescue import MODES, rescue, select_event

SEEDS = list(range(6801, 6833))
SOURCES = ['jobs/037_polar_tractable/diagnose_terminal_union.py', 'jobs/037_polar_tractable/rollback_frames.py',
    'jobs/037_polar_tractable/rollback_progressive.py', 'framework/polar_terminal_rescue.py',
    'tests/polar_terminal_rescue_test.py', 'framework/polar_native_rate_zero.py', 'framework/polar_fast_scl.py',
    'framework/polar_persistent_count.py', 'framework/polar_count_feedback.py', 'framework/polar_count_cavity.py',
    'framework/polar_full_pattern.py', 'framework/polar_tractable.py', 'baselines/polar.py', 'baselines/odma_polar.py',
    'benchmarks/polar_energy_geometry.py', 'uv.lock', 'pyproject.toml']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def metrics(action, bank, labels, k):
    truth, action = Counter(labels), Counter(action)
    matches = (truth & action).total()
    return dict(misses=k-matches, false_copies=action.total()-matches, output_copies=action.total(),
                bank_misses=sum(count for word, count in truth.items() if word not in bank))


def summarize(rows):
    comparators = ('primary', 'terminal12864', 'terminal51224')
    names = ('primary', *MODES)
    record = lambda row, name: row['primary'] if name == 'primary' else row['arms'][name]
    totals = {name:{key:sum(record(row, name)['metrics'][key] for row in rows)
                   for key in ('misses', 'false_copies', 'output_copies', 'bank_misses')} for name in names}
    costs = {name:sum(record(row, name)['complete_seconds'] for row in rows) for name in names}
    savings = {name:[record(row, name)['metrics']['misses']-row['arms']['union']['metrics']['misses'] for row in rows]
               for name in comparators}
    without_best = {name:sum(values)-max(values, default=0) for name, values in savings.items()}
    exclusive = set().union(*(set(row['exclusive_retained']) for row in rows))
    frames = sorted({row['seed'] for row in rows if row['exclusive_retained']})
    complete = all(row['primary']['meta']['complete'] and all(a['meta']['complete'] for a in row['arms'].values())
                   for row in rows)
    gate = dict(exclusive_discovery=len(exclusive) >= 2 and len(frames) >= 2,
        count_improvement=all(totals['union']['misses'] <= totals[name]['misses']-2 for name in comparators),
        spread=all(value >= 1 for value in without_best.values()), complete=complete,
        count_caps=all(0 <= record(row, name)['metrics']['output_copies'] <= 100 for row in rows for name in names),
        cost=costs['union'] <= 1.1*max(costs['terminal12864'], costs['terminal51224']))
    return dict(frames=len(rows), eligible_frames=sum(row['selected_event'] is not None for row in rows), totals=totals,
        complete_seconds=costs, savings_by_frame=savings, savings_without_best_frame=without_best,
        exclusive_retained=sorted(exclusive), exclusive_frames=frames, gates=gate, advance=all(gate.values()),
        supplemental_seconds={mode:sum(row['selection_seconds']+row['arms'][mode]['wall_seconds'] for row in rows)
                              for mode in MODES})


def main(out):
    started = time.perf_counter()
    design, preflight = [json.loads((out / name).read_text()) for name in ('design.json', 'preflight.json')]
    hashes = {name:digest(ROOT / name) for name in SOURCES}
    if (preflight.get('passed') is not True or hashes != preflight['source_sha256']
            or digest(out / 'design.json') != preflight['design_sha256']):
        raise ValueError('Require passed independent preflight and unchanged design/sources')
    if design['seeds'] != SEEDS or design['modes'] != list(MODES):
        raise ValueError('Fresh panel or arms differ from the prospective declaration')
    for name in SOURCES:
        path = out / 'source' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
    write(out / 'source_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=hashes,
        design_sha256=digest(out / 'design.json'), preflight_sha256=digest(out / 'preflight.json'),
        environment=dict(python=platform.python_version(), numpy=importlib.metadata.version('numpy'),
                         scipy=importlib.metadata.version('scipy'), platform=platform.platform())))
    rows = []
    for seed in SEEDS:
        tick = time.perf_counter()
        model, balance = geometry(seed)
        geometry_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        primary, primary_meta = primary_receiver(scenario)
        primary_wall = time.perf_counter()-tick
        baseline_cost = geometry_seconds+source_seconds+primary_wall
        tick = time.perf_counter()
        event, event_count = select_event(scenario, primary_meta)
        selection_seconds = time.perf_counter()-tick
        row = dict(seed=seed, frame=0, labels=labels, balance=balance, geometry_seconds=geometry_seconds,
            source_seconds=source_seconds, selected_event=event, eligible_events=event_count,
            selection_seconds=selection_seconds, primary=dict(action=sorted(primary.items()), bank=primary_meta['bank'],
                meta=primary_meta, wall_seconds=primary_wall, complete_seconds=baseline_cost,
                metrics=metrics(primary, primary_meta['bank'], labels, scenario.k)), arms={})
        for key, array in [('positions_sha256', model.positions), ('amplitudes_sha256', model.amplitudes), ('y_sha256', scenario.y)]:
            row[key] = hashlib.sha256(array.tobytes()).hexdigest()
        offset = (seed-SEEDS[0]) % len(MODES)
        order = MODES[offset:] + MODES[:offset]
        for mode in order:
            tick = time.perf_counter()
            action, bank, meta = rescue(scenario, primary, primary_meta, event, mode=mode)
            wall_seconds = time.perf_counter()-tick
            if event is None and (dict(action) != primary or bank != set(primary_meta['bank'])):
                raise AssertionError('No-event arm must return exactly the complete primary result')
            row['arms'][mode] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta,
                wall_seconds=wall_seconds, complete_seconds=baseline_cost+selection_seconds+wall_seconds,
                metrics=metrics(action, bank, labels, scenario.k))
        retained = set(dict(row['arms']['union']['action'])) & set(labels)
        controls = set(row['arms']['terminal12864']['bank']) | set(row['arms']['terminal51224']['bank'])
        row['new_retained'] = sorted(retained-set(primary_meta['bank']))
        row['exclusive_retained'] = sorted(retained-set(primary_meta['bank'])-controls)
        row['arm_order'] = list(order)
        write(out / f'frame_{seed}.json', row)
        rows.append(row)
        print(json.dumps(dict(seed=seed, eligible=event is not None, misses={'primary':row['primary']['metrics']['misses'],
            **{name:row['arms'][name]['metrics']['misses'] for name in MODES}}, exclusive=len(row['exclusive_retained']),
            elapsed_seconds=time.perf_counter()-started)), flush=True)
    if hashes != {name:digest(ROOT / name) for name in SOURCES}:
        raise AssertionError('Executed sources changed during the run')
    result = summarize(rows)
    result.update(scope=design['scope'], source_unchanged=True, elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    write(out / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
