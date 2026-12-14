"""Fresh confirmation of the unchanged raw128 control, with a separate legacy-readout attribution test."""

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
from framework.polar_legacy_continuation import continue_legacy
from rollback_frames import geometry, make_frame, native
from rollback_progressive import progressive
from diagnose_full_pattern import digest, evaluate, write_json

BASE = ROOT / 'results/polar_continued_largeB_2026-11-11'
SEEDS = list(range(6501, 6533))


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'source_freeze.json').exists() or list(out.glob('frame_*.json')):
        raise FileExistsError('Choose a fresh output directory')
    design = json.loads((BASE / 'raw_confirmation_design.json').read_text())
    checked = json.loads((BASE / 'raw_confirmation_audit/pre_main.json').read_text())
    if not checked['passed'] or checked['design_sha256'] != digest(BASE / 'raw_confirmation_design.json'):
        raise ValueError('Require a passing independent audit of this declaration')
    if any(digest(ROOT / p) != h for p,h in checked['source_sha256'].items()):
        raise ValueError('Audited sources changed after preflight')
    if design['panel']['seeds'] != SEEDS:
        raise ValueError('Driver and prospective panel disagree')
    (out / 'design.json').write_bytes((BASE / 'raw_confirmation_design.json').read_bytes())
    sources = ['baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py',
        'framework/polar_tractable.py', 'framework/polar_full_pattern.py', 'framework/polar_count_cavity.py',
        'framework/polar_legacy_continuation.py', 'tests/polar_legacy_continuation_test.py',
        'jobs/037_polar_tractable/rollback_frames.py', 'jobs/037_polar_tractable/rollback_progressive.py',
        'jobs/037_polar_tractable/rollback_rescue.py', 'jobs/037_polar_tractable/diagnose_full_pattern.py',
        'jobs/037_polar_tractable/diagnose_raw_confirmation.py']
    for relative in sources:
        target = out / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / relative).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), seeds=SEEDS,
        sources={p:digest(ROOT / p) for p in sources}, design_sha256=digest(out / 'design.json'),
        pre_main_sha256=digest(BASE / 'raw_confirmation_audit/pre_main.json'))
    write_json(out / 'source_freeze.json', manifest)
    return manifest


def summarize(rows):
    if [(r['seed'], r['frame']) for r in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError('Require all32 predetermined fresh frames in order')
    names = ('native', 'rollback', 'refit_only', 'raw128', 'legacy')
    totals = {a:{field:sum(r['metrics'][a][field] for r in rows) for field in
        ('matched_copies', 'misses', 'false_copies', 'output_copies', 'multiplicity_capable_oracle_bank_miss_floor')}
        for a in names}
    gains = [r['metrics']['rollback']['misses'] - r['metrics']['raw128']['misses'] for r in rows]
    versus_legacy = [r['metrics']['legacy']['misses'] - r['metrics']['raw128']['misses'] for r in rows]
    novel = {(r['seed'], w) for r in rows for w in r['new_retained']['raw128']}
    gates = dict(four_fewer_misses_than_rollback=sum(gains) >= 4,
        four_improved_frames=sum(g > 0 for g in gains) >= 4,
        two_net_after_largest_improvement_removed=sum(gains) - max(gains) >= 2,
        four_novel_retained_ids=len({w for _,w in novel}) >= 4,
        novel_on_three_frames=len({seed for seed,_ in novel}) >= 3,
        false_output_limit=totals['raw128']['false_copies'] <= totals['rollback']['false_copies'] + 2,
        per_frame_regression_limit=min(gains) >= -2,
        complete=all(r['arms'][a]['meta']['complete'] for r in rows for a in ('raw128', 'legacy')))
    overall, attribution = all(gates.values()), sum(versus_legacy) >= 2
    return dict(totals=totals, overall_gate=gates, overall_passed=overall,
        attribution_gate=dict(two_fewer_misses_than_legacy=attribution), attribution_passed=attribution,
        paired_gains=dict(versus_rollback=gains, versus_legacy=versus_legacy,
            improved_frames=sum(g > 0 for g in gains), regressed_frames=sum(g < 0 for g in gains),
            tied_frames=sum(g == 0 for g in gains), largest_improvement=max(gains),
            net_after_largest_removed=sum(gains)-max(gains)),
        discovery=dict(novel_retained_ids=len({w for _,w in novel}), novelty_frames=sorted({seed for seed,_ in novel})),
        receiver_with_geometry_seconds={a:sum(r['receiver_with_geometry_seconds'][a] for r in rows) for a in names},
        decision=('confirmed_receiver_gain_with_readout_feedback_advantage' if attribution else
                  'confirmed_receiver_gain_without_readout_attribution') if overall else 'fixed_raw_confirmation_failed_gate',
        scope='Independent confirmation of a fixed control selected after earlier outcomes; no pooling with selection panels')


def main(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows = []
    for seed in SEEDS:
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
        arms = {}
        for mode in (('raw128', 'legacy') if seed % 2 else ('legacy', 'raw128')):
            def progress(record):
                print(json.dumps(dict(seed=seed, **record)), flush=True)
            tick = time.perf_counter()
            if mode == 'raw128':
                action, bank, meta = continue_cavity(scenario, initial, base_bank, mode='raw128', progress=progress)
            else:
                action, bank, meta = continue_legacy(scenario, initial, base_bank, list(accepted),
                                                    native_meta['valid_ids'], found, progress=progress)
            arms[mode] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta,
                              wall_seconds=time.perf_counter() - tick)
        first = arms['raw128']['meta']
        refit_only = Counter(dict(first['initial_refit_action']))
        metrics = {'native':evaluate(Counter(accepted.keys()), native_meta['valid_ids'], labels, scenario.k),
                   'rollback':evaluate(initial, base_bank, labels, scenario.k),
                   'refit_only':evaluate(refit_only, base_bank, labels, scenario.k)}
        for mode, arm in arms.items():
            metrics[mode] = evaluate(Counter(dict(arm['action'])), arm['bank'], labels, scenario.k)
        new_retained = {m:sorted(set(labels).intersection(dict(arms[m]['action'])).difference(base_bank)) for m in arms}
        baseline = native_seconds + rollback_seconds
        costs = dict(native=native_seconds, rollback=baseline,
            refit_only=baseline + first['initial_bank_seconds'] + first['initial_refit']['seconds'])
        costs.update({m:baseline + a['wall_seconds'] for m,a in arms.items()})
        row = dict(seed=seed, frame=0, labels=labels, balance=balance, native_accepted=list(accepted),
            geometry_seconds=geometry_seconds, source_seconds=source_seconds,
            positions_sha256=hashlib.sha256(model.positions.tobytes()).hexdigest(),
            amplitudes_sha256=hashlib.sha256(model.amplitudes.tobytes()).hexdigest(),
            y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
            native_wall_seconds=native_seconds, rollback_wall_seconds=rollback_seconds, native_meta=native_meta,
            progressive_found=sorted(found), rollback_batches=batches, rollback_action=sorted(initial.items()),
            initial_bank=sorted(base_bank), arms=arms, metrics=metrics, new_retained=new_retained, receiver_seconds=costs,
            receiver_with_geometry_seconds={a:seconds + geometry_seconds for a,seconds in costs.items()})
        write_json(out / f'frame_{seed}.json', row)
        rows.append(row)
        print(json.dumps(dict(seed=seed, stage='frame_complete', misses={a:m['misses'] for a,m in metrics.items()},
                             elapsed_seconds=time.perf_counter()-started)), flush=True)
    result = summarize(rows)
    unchanged = {p:digest(ROOT / p) == h for p,h in manifest['sources'].items()}
    if not all(unchanged.values()):
        raise AssertionError('Executed sources changed after freeze')
    result.update(seeds=SEEDS, source_hashes_unchanged=unchanged,
        geometry_seconds=sum(r['geometry_seconds'] for r in rows), frame_source_seconds=sum(r['source_seconds'] for r in rows),
        elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
        source_freeze_sha256=digest(out / 'source_freeze.json'))
    write_json(out / 'summary.json', result)
    print(json.dumps(dict(decision=result['decision'], totals=result['totals'], overall_gate=result['overall_gate'],
                         attribution_gate=result['attribution_gate'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
