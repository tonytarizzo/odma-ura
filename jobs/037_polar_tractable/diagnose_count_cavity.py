"""Frozen complete-receiver comparison of occupied-message cavities and ordinary extra queries."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_count_cavity import continue_cavity
from rollback_frames import geometry, make_frame, native
from rollback_progressive import progressive
from diagnose_full_pattern import digest, evaluate, write_json

PANELS = {'development': list(range(6101, 6109)), 'validation': list(range(6201, 6209))}
RESTORATION = ('all_ids', 'ranked_restore')
RAW = ('raw128', 'raw512')
DECLARATION = ROOT / 'results/polar_continued_largeB_2026-11-11/cavity_design.json'


def freeze(out, panel, development):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'source_freeze.json').exists() or list(out.glob('frame_*.json')):
        raise FileExistsError('Choose a fresh output directory')
    modes = [*RESTORATION, *RAW]
    provenance = {}
    if panel == 'validation':
        if development is None:
            raise ValueError('Validation requires the frozen development directory')
        previous = json.loads((development / 'summary.json').read_text())
        selected = previous['selected_mode']
        if selected not in RESTORATION or not previous['eligible'][selected]:
            raise ValueError('Development did not select an eligible restoration policy')
        modes = [selected, *RAW]
        provenance = {'development_summary_sha256': digest(development / 'summary.json'), 'selected_mode': selected}
    design = json.loads(DECLARATION.read_text())
    if design['panel'][panel] != PANELS[panel] or design['budgets']['max_sweeps'] != 3:
        raise ValueError('Driver and prospective declaration disagree')
    (out / 'design.json').write_bytes(DECLARATION.read_bytes())
    sources = ['baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py',
        'framework/polar_tractable.py', 'framework/polar_full_pattern.py', 'framework/polar_count_cavity.py',
        'jobs/037_polar_tractable/rollback_frames.py', 'jobs/037_polar_tractable/rollback_progressive.py',
        'jobs/037_polar_tractable/rollback_rescue.py', 'jobs/037_polar_tractable/diagnose_full_pattern.py',
        'jobs/037_polar_tractable/diagnose_count_cavity.py', 'tests/polar_count_cavity_test.py']
    for relative in sources:
        target = out / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / relative).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), panel=panel, modes=modes, seeds=PANELS[panel],
                    sources={p: digest(ROOT / p) for p in sources}, design_sha256=digest(out / 'design.json'), **provenance)
    if panel == 'validation':
        prior = json.loads((development / 'source_freeze.json').read_text())
        if manifest['sources'] != prior['sources'] or manifest['design_sha256'] != prior['design_sha256']:
            raise ValueError('Validation must retain the development source and construction')
    write_json(out / 'source_freeze.json', manifest)
    return manifest


def summarize(rows, panel, modes):
    if [r['seed'] for r in rows] != PANELS[panel] or any(r['frame'] != 0 for r in rows):
        raise ValueError('Require the complete predetermined panel in order')
    arms = ['native', 'rollback', 'refit_only', *modes]
    totals = {a: {field: sum(r['metrics'][a][field] for r in rows) for field in
        ('matched_copies', 'misses', 'false_copies', 'output_copies', 'multiplicity_capable_oracle_bank_miss_floor')}
        for a in arms}
    costs = {a: sum(r['receiver_with_geometry_seconds'][a] for r in rows) for a in arms}
    gates, eligible, evidence = {}, {}, {}
    for mode in (m for m in RESTORATION if m in modes):
        retained = {(r['seed'], w) for r in rows for w in r['new_retained'][mode]}
        retained_ids = {w for _, w in retained}
        novelty_frames = {seed for seed, _ in retained}
        exclusive = {(r['seed'], w) for r in rows for w in r['new_retained'][mode]
                     if w not in set(r['arms']['raw128']['bank']) | set(r['arms']['raw512']['bank'])}
        comparators = ['rollback', 'refit_only', *RAW]
        gates[mode] = dict(two_fewer_misses_than_rollback=totals[mode]['misses'] <= totals['rollback']['misses'] - 2,
            fewer_misses_than_each_raw_and_refit=all(totals[mode]['misses'] < totals[a]['misses'] for a in ['refit_only', *RAW]),
            two_novel_retained_ids=len(retained_ids) >= 2, two_novelty_frames=len(novelty_frames) >= 2,
            retained_exclusive_to_both_raw_banks=len(exclusive) >= 1,
            false_output_limit=all(totals[mode]['false_copies'] <= totals[a]['false_copies'] + 2 for a in comparators),
            per_frame_regression_limit=all(r['metrics'][mode]['misses'] <= r['metrics']['rollback']['misses'] + 2 for r in rows),
            complete=all(r['arms'][a]['meta']['complete'] for r in rows for a in modes))
        eligible[mode] = all(gates[mode].values())
        evidence[mode] = dict(novel_retained_ids=len(retained_ids), novel_retained_frame_id_events=len(retained),
                              novelty_frames=sorted(novelty_frames),
                              retained_exclusive_to_both_raw_banks=len(exclusive))
    passed = [m for m in RESTORATION if eligible.get(m)]
    selected = min(passed, key=lambda m: (totals[m]['misses'], totals[m]['false_copies'], costs[m], RESTORATION.index(m))) if passed else None
    return dict(totals=totals, receiver_with_geometry_seconds=costs, gates=gates, eligible=eligible,
                selected_mode=selected, attribution=evidence,
                decision=('repeatable_complete_receiver_capability' if panel == 'validation' else 'fresh_validation_eligible')
                         if selected else 'declared_restoration_policies_failed_gate',
                scope='Complete observed-count receivers on fresh frames; approximate outside law/local optimization, no Bayes-optimality claim')


def main(out, panel, development):
    started = time.perf_counter()
    manifest = freeze(out, panel, development)
    modes, rows = manifest['modes'], []
    for seed in PANELS[panel]:
        tick = time.perf_counter()
        model, balance = geometry(seed)
        geometry_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        accepted, native_meta = native(scenario)
        native_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        initial, found, batches, _ = progressive(scenario, list(accepted), native_meta['valid_ids'], 'ungated')
        rollback_seconds = time.perf_counter() - tick
        base_bank = set(native_meta['valid_ids']).union(found, initial)
        arms, initial_refits = {}, []
        offset = seed % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            def progress(record):
                print(json.dumps(dict(seed=seed, **record)), flush=True)
            tick = time.perf_counter()
            action, bank, meta = continue_cavity(scenario, initial, base_bank, mode=mode, progress=progress)
            wall_seconds = time.perf_counter() - tick
            arms[mode] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta, wall_seconds=wall_seconds)
            initial_refits.append(meta['initial_refit_action'])
        if any(a != initial_refits[0] for a in initial_refits):
            raise AssertionError('Common initial-bank readout differs between arms')
        refit_only = Counter(dict(initial_refits[0]))
        metrics = {'native': evaluate(Counter(accepted.keys()), native_meta['valid_ids'], labels, scenario.k),
                   'rollback': evaluate(initial, base_bank, labels, scenario.k),
                   'refit_only': evaluate(refit_only, base_bank, labels, scenario.k)}
        for mode in modes:
            metrics[mode] = evaluate(Counter(dict(arms[mode]['action'])), arms[mode]['bank'], labels, scenario.k)
        new_retained = {m: sorted(set(labels).intersection(dict(arms[m]['action'])).difference(base_bank)) for m in modes}
        first_meta = arms[modes[0]]['meta']
        costs = dict(native=native_seconds, rollback=native_seconds + rollback_seconds,
            refit_only=native_seconds + rollback_seconds + first_meta['initial_bank_seconds'] + first_meta['initial_refit']['seconds'])
        costs.update({m: native_seconds + rollback_seconds + arms[m]['wall_seconds'] for m in modes})
        row = dict(seed=seed, frame=0, truth=labels, native_accepted=list(accepted), y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
            positions_sha256=hashlib.sha256(model.positions.tobytes()).hexdigest(),
            amplitudes_sha256=hashlib.sha256(model.amplitudes.tobytes()).hexdigest(),
            balance=balance, geometry_seconds=geometry_seconds, source_seconds=source_seconds,
            native_wall_seconds=native_seconds, rollback_wall_seconds=rollback_seconds, native_meta=native_meta,
            rollback_batches=batches, rollback_action=sorted(initial.items()), initial_bank=sorted(base_bank), arms=arms,
            metrics=metrics, new_retained=new_retained, receiver_seconds=costs,
            receiver_with_geometry_seconds={a: seconds + geometry_seconds for a, seconds in costs.items()})
        tick = time.perf_counter()
        write_json(out / f'frame_{seed}.json', row)
        row['serialization_seconds'] = time.perf_counter() - tick
        rows.append(row)
        print(json.dumps(dict(seed=seed, stage='frame_complete', misses={a:m['misses'] for a,m in metrics.items()},
                             elapsed_seconds=time.perf_counter()-started)), flush=True)
    result = summarize(rows, panel, modes)
    unchanged = {p: digest(ROOT / p) == h for p, h in manifest['sources'].items()}
    if not all(unchanged.values()):
        raise AssertionError('Executed sources changed after freeze')
    result.update(panel=panel, modes=modes, seeds=PANELS[panel], source_hashes_unchanged=unchanged,
        geometry_seconds=sum(r['geometry_seconds'] for r in rows), frame_source_seconds=sum(r['source_seconds'] for r in rows),
        artifact_serialization_by_frame=[dict(seed=r['seed'], seconds=r['serialization_seconds']) for r in rows],
        serialization_seconds=sum(r['serialization_seconds'] for r in rows),
        elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
        source_freeze_sha256=digest(out / 'source_freeze.json'))
    write_json(out / 'summary.json', result)
    print(json.dumps(dict(decision=result['decision'], selected_mode=result['selected_mode'], totals=result['totals'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--panel', choices=tuple(PANELS), default='development')
    parser.add_argument('--development-dir', type=Path)
    args = parser.parse_args()
    main(args.out, args.panel, args.development_dir)
