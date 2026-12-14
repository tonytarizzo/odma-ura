"""Fresh complete-receiver confirmation of strict endpoint count-growth continuation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_count_growth import run as count_growth
from framework.polar_progress_continuation import run as conditional_fourth
from rollback_frames import geometry, make_frame
from diagnose_full_pattern import digest, evaluate, write_json
from diagnose_native_rate_zero import NATIVE_KEYS, input_snapshot
from diagnose_progress_confirmation import valid_action
from diagnose_count_growth import SOURCES as DEVELOPMENT_SOURCES, semantic, verify_prefix, verify_growth

DEVELOPMENT = ROOT/'results/polar_dec35_exploration_2026-11-11/count_growth'
BASE = DEVELOPMENT/'confirmation'
SEEDS = list(range(7301, 7429))
MODES = ('A', 'B')
ORDERS = (MODES, tuple(reversed(MODES)))
SOURCES = list(dict.fromkeys(DEVELOPMENT_SOURCES+[
    'jobs/037_polar_tractable/diagnose_count_growth_confirmation.py', 'tests/polar_count_growth_confirmation_test.py']))
GATES = dict(minimum_net_missed_copies_saved_B_vs_A=4, minimum_improved_frames_B_vs_A=2,
    minimum_net_saved_after_removing_best_frame=1, maximum_single_frame_miss_regression=2,
    all128_complete_legal_and_converged=True, all_sources_inputs_initialization_and_prefix_checks=True,
    integer_stopping_bounds=True)


def source_hashes():
    return {name:digest(ROOT/name) for name in SOURCES}


def evidence_hashes():
    paths = [DEVELOPMENT/'main'/f'frame_{seed}.json' for seed in range(7101, 7229)]
    paths += [DEVELOPMENT/'main'/name for name in ('summary.json', 'source_freeze.json')]
    paths += [DEVELOPMENT/'audit'/name for name in ('plan.json', 'outcomes.py', 'outcomes.json', 'outcomes_freeze.json')]
    paths += [DEVELOPMENT/name for name in ('design.json', 'pre_main.json', 'interface_version.json',
        'feedback_extension.patch', 'provider_finite.json', 'source_before/framework/polar_count_feedback.py')]
    paths += [DEVELOPMENT.parent/'algebra/count_growth'/name for name in ('declaration.json', 'finite.py', 'finite.json')]
    paths += [BASE/'provider_driver_finite.json']
    return {str(path.relative_to(ROOT)):digest(path) for path in paths}


def check_design(design):
    assert design['panel']['seeds'] == SEEDS and design['panel']['frame'] == 0 and design['panel']['frames'] == 128
    assert design['gates'] == GATES and set(design['arms']) == set(MODES)
    contract = dict(payload_bits=87, pattern_bits=13, B=100, CRC=16, Nc=512, P=8192, n=30000, K=100,
        noise_variance='1/(200*10**0.05)', sampling='iid')
    assert all(design['contract'][key] == value for key,value in contract.items())


def freeze(out):
    if out.exists():
        raise FileExistsError('Choose a fresh output directory')
    design = json.loads((BASE/'design.json').read_text())
    check_design(design)
    checked = json.loads((BASE/'pre_main.json').read_text())
    sources, evidence = source_hashes(), evidence_hashes()
    if (checked.get('passed') is not True or checked['design_sha256'] != digest(BASE/'design.json')
            or checked['source_sha256'] != sources or checked['evidence_sha256'] != evidence):
        raise ValueError('Require independent preflight binding this design, all sources and audited development evidence')
    development = json.loads((DEVELOPMENT/'main/summary.json').read_text())
    audited = json.loads((DEVELOPMENT/'audit/outcomes.json').read_text())
    finite = json.loads((BASE/'provider_driver_finite.json').read_text())
    assert development['passed'] and audited['passed'] and audited['reconstructed_summary']['passed']
    assert all(development[key] == value for key,value in audited['reconstructed_summary'].items())
    assert finite['passed'] and finite['source_sha256'] == sources and finite['design_sha256'] == digest(BASE/'design.json')
    assert audited['input_sha256'][str((DEVELOPMENT/'main/source_freeze.json').relative_to(ROOT))] == digest(
        DEVELOPMENT/'main/source_freeze.json')
    for seed in range(7101, 7229):
        name = str((DEVELOPMENT/'main'/f'frame_{seed}.json').relative_to(ROOT))
        assert audited['input_sha256'][name] == evidence[name]
    out.mkdir(parents=True)
    (out/'design.json').write_bytes((BASE/'design.json').read_bytes())
    for name in SOURCES:
        destination = out/'source'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT/name).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=sources, evidence_sha256=evidence,
        design_sha256=digest(BASE/'design.json'), pre_main_sha256=digest(BASE/'pre_main.json'))
    write_json(out/'source_freeze.json', manifest)
    return manifest


def run_arm(scenario, mode):
    if mode == 'A':
        return conditional_fourth(scenario)
    if mode == 'B':
        return count_growth(scenario)
    raise ValueError('Require one of the two frozen complete receiver arms')


def continuation_arm(arm):
    meta = arm['meta']
    return dict(meta=meta['continuation'], action=[tuple(pair) for pair in arm['action']],
        cancellation_action=[tuple(pair) for pair in meta['cancellation_action']], bank=meta['bank'])


def receiver_checks(arms, k):
    a, b = (arms[name]['meta'] for name in MODES)
    native = all(a['native'][key] == b['native'][key] for key in NATIVE_KEYS)
    initialization = native and all(semantic(a[key]) == semantic(b[key]) for key in
        ('rollback_action', 'rollback_batches', 'base_bank'))
    initialization = initialization and semantic(a['continuation']['initial_refit']) == semantic(b['continuation']['initial_refit'])
    adapted = [continuation_arm(arms[name]) for name in MODES]
    try:
        prefix = verify_prefix(*adapted, set(a['base_bank']), k)
    except AssertionError:
        prefix = None
    try:
        bounds = verify_growth(adapted[1], k)
    except AssertionError:
        bounds = False
    return dict(native_aggregates=native, initialization=initialization, original_prefix=prefix is not None,
        prefix=prefix, integer_bounds=bool(bounds),
        scope='Recorded native aggregates and complete non-timing continuation prefix; native ordered lists were not recorded.')


def summarize(rows):
    if [(row['seed'], row['frame']) for row in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError('Require all128 predetermined frames in fixed order')
    keys = ('matched_copies', 'misses', 'false_copies', 'output_copies', 'multiplicity_capable_oracle_bank_miss_floor')
    totals = {name:{key:sum(row['metrics'][name][key] for row in rows) for key in keys} for name in MODES}
    gains = [row['metrics']['A']['misses']-row['metrics']['B']['misses'] for row in rows]
    fits = [fit for row in rows for name in MODES for fit in [row['arms'][name]['meta']['continuation']['initial_refit'],
        *[refit['meta'] for refit in row['arms'][name]['meta']['continuation']['refits']]]]
    for index,row in enumerate(rows):
        if row['order'] != list(ORDERS[index % 2]):
            raise ValueError('Require the frozen alternating complete-arm order')
        for name in MODES:
            arm, cont = row['arms'][name], row['arms'][name]['meta']['continuation']
            if (len(cont['queries']) != cont['actual_scl_calls']+cont['cache_hits']
                    or cont['cache_hits'] != sum(q['cache_hit'] for q in cont['queries'])):
                raise ValueError('Inconsistent physical, logical and cached continuation counters')
            if not math.isfinite(arm['wall_seconds']) or arm['wall_seconds'] <= 0:
                raise ValueError('Require finite positive complete external receiver costs')
            assert arm['meta']['total_seconds'] <= arm['wall_seconds']
            assert row['receiver_with_geometry_seconds'][name] == row['geometry_seconds']+arm['wall_seconds']
    gates = dict(four_net_saved_copies=sum(gains) >= 4, two_improved_frames=sum(g > 0 for g in gains) >= 2,
        net_without_best_frame=sum(gains)-max(gains) >= 1, no_frame_regression_over_two=min(gains) >= -2,
        all128_complete=all(row['arms'][name]['meta']['complete'] for row in rows for name in MODES),
        all_refits_converged=all(fit['converged'] for fit in fits),
        all_output_counts_legal=all(all(row['legal_actions'].values()) for row in rows),
        inputs_unchanged=all(all(row['original_inputs_unchanged'].values()) for row in rows),
        initialization_and_prefix=all(row['checks']['initialization'] and row['checks']['original_prefix'] for row in rows),
        integer_bounds=all(row['checks']['integer_bounds'] for row in rows))
    costs = {name:sum(row['receiver_with_geometry_seconds'][name] for row in rows) for name in MODES}
    stages = {name:dict(native_seconds=sum(row['arms'][name]['meta']['native']['seconds'] for row in rows),
        rollback_seconds=sum(row['arms'][name]['meta']['rollback_seconds'] for row in rows),
        continuation_seconds=sum(row['arms'][name]['meta']['continuation']['seconds'] for row in rows),
        support_completion_seconds=sum(row['arms'][name]['meta']['support_completion']['seconds'] for row in rows),
        native_preparation_seconds=sum(row['arms'][name]['meta']['native_repetition_preparation_seconds'] for row in rows),
        complete_wall_seconds=sum(row['arms'][name]['wall_seconds'] for row in rows)) for name in MODES}
    differences = [dict(seed=row['seed'], misses_saved=gain,
        false_copy_change=row['metrics']['B']['false_copies']-row['metrics']['A']['false_copies'],
        complete_cost_change=row['receiver_with_geometry_seconds']['B']-row['receiver_with_geometry_seconds']['A'])
        for row,gain in zip(rows, gains, strict=True)]
    return dict(frames=len(rows), passed=all(gates.values()), gates=gates, totals=totals,
        count_pupe={name:totals[name]['misses']/12800 for name in MODES}, net_misses_saved=sum(gains),
        best_frame_gain=max(gains), net_without_best_frame=sum(gains)-max(gains), maximum_frame_regression=max(0,-min(gains)),
        better_frames=sum(g > 0 for g in gains), worse_frames=sum(g < 0 for g in gains), tied_frames=gains.count(0),
        extended_frames=[row['seed'] for row in rows if row['arms']['B']['meta']['continuation']['later_sweeps']],
        receiver_with_geometry_seconds=costs, B_over_A_cost_ratio=costs['B']/costs['A'], B_minus_A_seconds=costs['B']-costs['A'],
        stage_seconds=stages, geometry_seconds=sum(row['geometry_seconds'] for row in rows),
        source_seconds=sum(row['source_seconds'] for row in rows), verification_seconds=sum(row['verification_seconds'] for row in rows),
        logical_queries={name:sum(len(row['arms'][name]['meta']['continuation']['queries']) for row in rows) for name in MODES},
        actual_continuation_scl_calls={name:sum(row['arms'][name]['meta']['continuation']['actual_scl_calls'] for row in rows)
            for name in MODES},
        cache_hits={name:sum(row['arms'][name]['meta']['continuation']['cache_hits'] for row in rows) for name in MODES},
        native_scl_calls={name:sum(row['arms'][name]['meta']['native']['calls'] for row in rows) for name in MODES},
        completed_blocks={name:sum(len(row['arms'][name]['meta']['continuation']['sweeps']) for row in rows) for name in MODES},
        later_blocks=sum(row['arms']['B']['meta']['continuation']['later_sweeps'] for row in rows),
        additional_logical_queries=sum(q['sweep'] >= 4 for row in rows for q in row['arms']['B']['meta']['continuation']['queries']),
        retained_true_IDs_absent_A_bank=sorted(set().union(*(set(row['exclusive_retained_true']) for row in rows))),
        retained_false_IDs_absent_A_bank=sorted(set().union(*(set(row['exclusive_retained_false']) for row in rows))),
        source_repeated_copies=sum(row['source_repeated_copies'] for row in rows),
        source_pattern_collision_copies=sum(row['source_pattern_collision_copies'] for row in rows),
        paired_frame_differences=differences,
        scope='Fresh cold complete original-system comparison at one fixed configuration. No runtime-ratio gate, '
              'historical initialization credit, native ordered-list replay claim or asymptotic scalability claim.')


def main(out):
    started = time.perf_counter()
    manifest, rows, serialization_seconds = freeze(out), [], 0.
    for index, seed in enumerate(SEEDS):
        tick = time.perf_counter()
        model, balance = geometry(seed)
        geometry_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        before = input_snapshot(scenario)
        original_model, original_code = scenario.model, scenario.model.code
        verification_seconds = time.perf_counter()-tick
        arms, unchanged, legal = {}, {}, {}
        order = ORDERS[index % 2]
        for name in order:
            tick = time.perf_counter()
            counts, meta = run_arm(scenario, name)
            wall = time.perf_counter()-tick
            arms[name] = dict(action=sorted(counts.items()), meta=meta, wall_seconds=wall)
            tick = time.perf_counter()
            unchanged[name] = (scenario.model is original_model and scenario.model.code is original_code
                and input_snapshot(scenario) == before)
            legal[name] = valid_action(scenario, arms[name]['action']) and valid_action(scenario, meta['cancellation_action'])
            verification_seconds += time.perf_counter()-tick
            print(json.dumps(dict(seed=seed, stage='complete_arm', arm=name, seconds=wall)), flush=True)
        tick = time.perf_counter()
        checks = receiver_checks(arms, int(scenario.k))
        metrics = {name:evaluate(Counter(dict(arm['action'])), arm['meta']['bank'], labels, scenario.k) for name,arm in arms.items()}
        cancellation = {name:evaluate(Counter(dict(arm['meta']['cancellation_action'])), arm['meta']['bank'], labels, scenario.k)
            for name,arm in arms.items()}
        truth, patterns = Counter(labels), Counter(word >> model.b for word in labels)
        a_bank, b_bank = (set(arms[name]['meta']['bank']) for name in MODES)
        exclusive = set(word for word,_ in arms['B']['action'])-a_bank
        newly_found = b_bank-a_bank
        events = []
        for query in arms['B']['meta']['continuation']['queries']:
            for word in query['new_ids']:
                if word in newly_found:
                    events.append(dict(word=word, query=query['query'], sweep=query['sweep'], pattern=query['pattern'],
                        pending=query['pending'], true=word in truth, retained=word in dict(arms['B']['action'])))
        assert set(event['word'] for event in events) == newly_found
        verification_seconds += time.perf_counter()-tick
        row = dict(seed=seed, frame=0, labels=labels, balance=balance, order=list(order), arms=arms, metrics=metrics,
            cancellation_metrics=cancellation, input_snapshot=before, original_inputs_unchanged=unchanged, legal_actions=legal,
            checks=checks, geometry_seconds=geometry_seconds, source_seconds=source_seconds,
            verification_seconds=verification_seconds,
            receiver_with_geometry_seconds={name:geometry_seconds+arm['wall_seconds'] for name,arm in arms.items()},
            exclusive_retained_true=sorted(exclusive & set(truth)), exclusive_retained_false=sorted(exclusive-set(truth)),
            new_bank_ids=events, source_repeated_copies=sum(count-1 for count in truth.values()),
            source_pattern_collision_copies=sum(count-1 for count in patterns.values()))
        rows.append(row)
        tick = time.perf_counter()
        write_json(out/f'frame_{seed}.json', row)
        serialization_seconds += time.perf_counter()-tick
        print(json.dumps(dict(seed=seed, stage='frame_complete', misses={name:metrics[name]['misses'] for name in MODES},
            later_blocks=arms['B']['meta']['continuation']['later_sweeps'], elapsed_seconds=time.perf_counter()-started)), flush=True)
    assert source_hashes() == manifest['source_sha256'] and evidence_hashes() == manifest['evidence_sha256']
    assert digest(BASE/'design.json') == manifest['design_sha256'] and digest(BASE/'pre_main.json') == manifest['pre_main_sha256']
    result = summarize(rows)
    result.update(all_sources_and_evidence_unchanged=True, elapsed_seconds=time.perf_counter()-started,
        serialization_seconds=serialization_seconds, source_freeze_sha256=digest(out/'source_freeze.json'),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024))
    write_json(out/'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out.resolve())
