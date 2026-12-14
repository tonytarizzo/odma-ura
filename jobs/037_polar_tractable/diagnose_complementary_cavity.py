"""Fresh complete-receiver gate for independent cavity/raw discovery and a common physical bank decision."""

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
from framework.polar_complementary_cavity import continue_complementary, continue_raw210
from rollback_frames import geometry, make_frame, native
from rollback_progressive import progressive
from diagnose_full_pattern import digest, evaluate, write_json

BASE = ROOT / 'results/polar_continued_largeB_2026-11-11'
PANELS = {'development':list(range(6301, 6317)), 'validation':list(range(6401, 6417))}
COMPARATORS = ('rollback', 'refit_only', 'all_ids', 'raw128', 'raw210')


def freeze(out, panel, development):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'source_freeze.json').exists() or list(out.glob('frame_*.json')):
        raise FileExistsError('Choose a fresh output directory')
    design = json.loads((BASE / 'complementary_design.json').read_text())
    checked = json.loads((BASE / 'complementary_audit/pre_main.json').read_text())
    if not checked['passed'] or checked['design_sha256'] != digest(BASE / 'complementary_design.json'):
        raise ValueError('Require a passing independent audit of this declaration')
    if any(digest(ROOT / p) != h for p,h in checked['source_sha256'].items()):
        raise ValueError('Audited sources changed after preflight')
    if design['panel'][panel] != PANELS[panel]:
        raise ValueError('Driver and prospective panel disagree')
    provenance = {}
    if panel == 'validation':
        if development is None:
            raise ValueError('Validation requires the frozen development directory')
        previous = json.loads((development / 'summary.json').read_text())
        if not previous['passed']:
            raise ValueError('Development did not license fresh validation')
        provenance = {'development_summary_sha256':digest(development / 'summary.json')}
    (out / 'design.json').write_bytes((BASE / 'complementary_design.json').read_bytes())
    sources = ['baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py',
        'framework/polar_tractable.py', 'framework/polar_full_pattern.py', 'framework/polar_count_cavity.py',
        'framework/polar_complementary_cavity.py', 'tests/polar_complementary_cavity_test.py',
        'jobs/037_polar_tractable/rollback_frames.py', 'jobs/037_polar_tractable/rollback_progressive.py',
        'jobs/037_polar_tractable/rollback_rescue.py', 'jobs/037_polar_tractable/diagnose_full_pattern.py',
        'jobs/037_polar_tractable/diagnose_complementary_cavity.py']
    for relative in sources:
        target = out / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / relative).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), panel=panel, seeds=PANELS[panel],
        sources={p:digest(ROOT / p) for p in sources}, design_sha256=digest(out / 'design.json'),
        pre_main_sha256=digest(BASE / 'complementary_audit/pre_main.json'), **provenance)
    if panel == 'validation':
        prior = json.loads((development / 'source_freeze.json').read_text())
        if manifest['sources'] != prior['sources'] or manifest['design_sha256'] != prior['design_sha256']:
            raise ValueError('Validation must retain the development construction and source')
    write_json(out / 'source_freeze.json', manifest)
    return manifest


def summarize(rows, panel):
    if [(r['seed'], r['frame']) for r in rows] != [(seed, 0) for seed in PANELS[panel]]:
        raise ValueError('Require all16 predetermined frames in order')
    names = ('native', *COMPARATORS, 'complementary')
    totals = {a:{field:sum(r['metrics'][a][field] for r in rows) for field in
        ('matched_copies', 'misses', 'false_copies', 'output_copies', 'multiplicity_capable_oracle_bank_miss_floor')}
        for a in names}
    novel = {(r['seed'], w) for r in rows for w in r['new_retained']['complementary']}
    raw_exclusive = {(r['seed'], w) for r in rows for w in r['new_retained']['complementary']
                     if w not in set(r['arms']['raw210']['bank'])}
    cavity_exclusive = {(r['seed'], w) for r in rows for w in r['new_retained']['complementary']
                        if w not in set(r['arms']['all_ids']['bank'])}
    union = totals['complementary']
    gates = dict(four_fewer_misses_than_rollback=union['misses'] <= totals['rollback']['misses'] - 4,
        fewer_than_refit_and_each_branch=all(union['misses'] < totals[a]['misses'] for a in ('refit_only', 'all_ids', 'raw128')),
        two_fewer_misses_than_raw210=union['misses'] <= totals['raw210']['misses'] - 2,
        four_novel_retained_ids=len({w for _,w in novel}) >= 4,
        novel_on_three_frames=len({seed for seed,_ in novel}) >= 3,
        two_raw210_exclusive_ids=len({w for _,w in raw_exclusive}) >= 2,
        raw210_exclusive_on_two_frames=len({seed for seed,_ in raw_exclusive}) >= 2,
        one_id_absent_cavity_bank=len({w for _,w in cavity_exclusive}) >= 1,
        false_output_limit=all(union['false_copies'] <= totals[a]['false_copies'] + 2 for a in COMPARATORS),
        per_frame_regression_limit=all(r['metrics']['complementary']['misses'] <= r['metrics']['rollback']['misses'] + 2 for r in rows),
        complete=all(r['arms'][a]['meta']['complete'] for r in rows for a in ('complementary', 'all_ids', 'raw128', 'raw210')))
    passed = all(gates.values())
    return dict(totals=totals, gates=gates, passed=passed,
        attribution=dict(novel_retained_ids=len({w for _,w in novel}), novelty_frames=sorted({seed for seed,_ in novel}),
            retained_raw210_exclusive_ids=len({w for _,w in raw_exclusive}),
            raw210_exclusive_frames=sorted({seed for seed,_ in raw_exclusive}),
            retained_ids_absent_all_ids_bank=len({w for _,w in cavity_exclusive})),
        receiver_with_geometry_seconds={a:sum(r['receiver_with_geometry_seconds'][a] for r in rows) for a in names},
        decision=('repeatable_complete_receiver_capability' if panel == 'validation' else 'fresh_validation_eligible')
                 if passed else 'declared_complementary_receiver_failed_gate',
        scope='Original-encoder complete observed-count receiver; independent discovery branches, common approximate count mode')


def main(out, panel, development):
    started = time.perf_counter()
    manifest = freeze(out, panel, development)
    rows = []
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
        arms = {}
        order = ('complementary', 'raw210') if seed % 2 else ('raw210', 'complementary')
        for mode in order:
            def progress(record):
                print(json.dumps(dict(seed=seed, **record)), flush=True)
            continuation = continue_complementary if mode == 'complementary' else continue_raw210
            tick = time.perf_counter()
            action, bank, meta = continuation(scenario, initial, base_bank, progress=progress)
            arms[mode] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta,
                              wall_seconds=time.perf_counter() - tick)
        branches = arms['complementary']['meta']['branches']
        for mode in ('all_ids', 'raw128'):
            arms[mode] = branches[mode]
        initial_refits = [arms[a]['meta']['initial_refit_action'] for a in ('all_ids', 'raw128', 'raw210')]
        if any(a != initial_refits[0] for a in initial_refits):
            raise AssertionError('Common initial-bank count action differs between arms')
        refit_only = Counter(dict(initial_refits[0]))
        metrics = {'native':evaluate(Counter(accepted.keys()), native_meta['valid_ids'], labels, scenario.k),
                   'rollback':evaluate(initial, base_bank, labels, scenario.k),
                   'refit_only':evaluate(refit_only, base_bank, labels, scenario.k)}
        for mode, arm in arms.items():
            metrics[mode] = evaluate(Counter(dict(arm['action'])), arm['bank'], labels, scenario.k)
        new_retained = {m:sorted(set(labels).intersection(dict(arms[m]['action'])).difference(base_bank)) for m in arms}
        baseline = native_seconds + rollback_seconds
        refit_meta = arms['all_ids']['meta']
        costs = dict(native=native_seconds, rollback=baseline,
            refit_only=baseline + refit_meta['initial_bank_seconds'] + refit_meta['initial_refit']['seconds'])
        costs.update({m:baseline + a['wall_seconds'] for m,a in arms.items()})
        row = dict(seed=seed, frame=0, labels=labels, balance=balance, native_accepted=list(accepted),
            geometry_seconds=geometry_seconds, source_seconds=source_seconds,
            positions_sha256=hashlib.sha256(model.positions.tobytes()).hexdigest(),
            amplitudes_sha256=hashlib.sha256(model.amplitudes.tobytes()).hexdigest(),
            y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
            native_wall_seconds=native_seconds, rollback_wall_seconds=rollback_seconds, native_meta=native_meta,
            rollback_batches=batches, rollback_action=sorted(initial.items()), initial_bank=sorted(base_bank),
            arms=arms, metrics=metrics, new_retained=new_retained, receiver_seconds=costs,
            receiver_with_geometry_seconds={a:seconds + geometry_seconds for a,seconds in costs.items()})
        write_json(out / f'frame_{seed}.json', row)
        rows.append(row)
        print(json.dumps(dict(seed=seed, stage='frame_complete', misses={a:m['misses'] for a,m in metrics.items()},
                             elapsed_seconds=time.perf_counter()-started)), flush=True)
    result = summarize(rows, panel)
    unchanged = {p:digest(ROOT / p) == h for p,h in manifest['sources'].items()}
    if not all(unchanged.values()):
        raise AssertionError('Executed sources changed after freeze')
    result.update(panel=panel, seeds=PANELS[panel], source_hashes_unchanged=unchanged,
        geometry_seconds=sum(r['geometry_seconds'] for r in rows), frame_source_seconds=sum(r['source_seconds'] for r in rows),
        elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
        source_freeze_sha256=digest(out / 'source_freeze.json'))
    write_json(out / 'summary.json', result)
    print(json.dumps(dict(decision=result['decision'], totals=result['totals'], gates=result['gates'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--panel', choices=tuple(PANELS), default='development')
    parser.add_argument('--development-dir', type=Path)
    args = parser.parse_args()
    main(args.out, args.panel, args.development_dir)
