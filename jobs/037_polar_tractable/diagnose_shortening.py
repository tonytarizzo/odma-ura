"""Fixed paid-context census of exact c[0]=0 shortening; no receiver or target-selected queries."""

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
from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash
from framework.polar_full_pattern import CountBank
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_shortened_scl import ShortenedPolarCode
from framework.polar_tractable import integer
from rollback_frames import geometry, make_frame
from diagnose_native_rate_zero import input_snapshot
from diagnose_all_stage_repetition import SOURCES as OLD_SOURCES
from diagnose_stage_repetition import digest, metric_check, normalized, write

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11/shortening'
OLD = BASE.parent/'repetition/stage_extension/receiver/main'
SEEDS = list(range(7001, 7017))
NAMES = ('ordinary128', 'repetition128', 'erasure128', 'shortened128', 'ordinary512')
PROVIDERS = (PolarCode, RepetitionPolarCode, RepetitionPolarCode, ShortenedPolarCode, PolarCode)
SOURCES = list(dict.fromkeys(OLD_SOURCES + ['framework/polar_shortened_scl.py', 'tests/polar_shortened_scl_test.py',
    'jobs/037_polar_tractable/diagnose_shortening.py', 'tests/polar_shortening_driver_test.py']))


def source_hashes():
    return {name: digest(ROOT/name) for name in SOURCES}


def evidence_hashes():
    constant = BASE.parent/'algebra/constant_coordinate'
    paths = [OLD/f'frame_{seed}.json' for seed in SEEDS]
    paths += [OLD/'source_freeze.json', OLD/'summary.json', OLD.parent/'audit_review.py', OLD.parent/'audit_review.json']
    paths += [constant/name for name in ('finite.py', 'assessment.json', 'prior_assessment_bound.json',
                                       'advisory_revision.json')]
    paths += [constant.parent/'constant_coordinate_assessment.json']
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def freeze(out, capture=None):
    if out.exists():
        raise FileExistsError(out)
    design = json.loads((BASE/'design.json').read_text())
    preflight = json.loads((BASE/'pre_main.json').read_text())
    sources, evidence = source_hashes(), evidence_hashes()
    assert preflight['passed'] and preflight['design_sha256'] == digest(BASE/'design.json')
    assert preflight['source_sha256'] == sources and preflight['evidence_sha256'] == evidence
    assert design['panel']['seeds'] == SEEDS and design['panel']['expected_actual_calls'] == 2048
    assert design['gates']['minimum_globally_distinct_new_true_IDs_absent_primary_final_bank'] == 2
    assert design['gates']['minimum_frames_with_new_true_IDs'] == 2
    assert design['gates']['minimum_new_true_IDs_absent_full_frame_erasure_union'] == 1
    assert design['gates']['maximum_shortened_to_repetition_setup_query_association_ratio'] == 2.
    inputs = {}
    if capture is not None:
        summary = json.loads((capture/'summary.json').read_text())
        previous = json.loads((capture/'source_freeze.json').read_text())
        assert summary['passed'] and summary['actual_calls'] == 2048
        assert previous['sources'] == sources and previous['evidence'] == evidence
        assert previous['design_sha256'] == digest(BASE/'design.json')
        assert summary['source_freeze_sha256'] == digest(capture/'source_freeze.json')
        paths = [capture/'summary.json', capture/'source_freeze.json']
        paths += [capture/f'frame_{seed}.{suffix}' for seed in SEEDS for suffix in ('json', 'npz')]
        inputs = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    out.mkdir(parents=True)
    (out/'design.json').write_bytes((BASE/'design.json').read_bytes())
    for name in SOURCES:
        target = out/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), sources=sources, evidence=evidence,
        capture_inputs=inputs, design_sha256=digest(BASE/'design.json'), preflight_sha256=digest(BASE/'pre_main.json'))
    write(out/'source_freeze.json', manifest)
    return manifest


def unchanged(manifest):
    assert source_hashes() == manifest['sources'] and evidence_hashes() == manifest['evidence']
    assert digest(BASE/'design.json') == manifest['design_sha256']
    assert digest(BASE/'pre_main.json') == manifest['preflight_sha256']
    for name, sha in manifest['capture_inputs'].items():
        assert digest(ROOT/name) == sha


def apply_moves(action, moves, k):
    result = Counter(action)
    for move in moves:
        old, new, kind = move['old'], move['new'], move['kind']
        assert kind in ('add', 'drop', 'swap')
        assert (old is not None) == (kind in ('drop', 'swap'))
        assert (new is not None) == (kind in ('add', 'swap'))
        if old is not None:
            assert result[old] > 0
            result[old] -= 1
            if not result[old]:
                del result[old]
        if new is not None:
            result[new] += 1
        assert result.total() <= k and k-result.total() == move['outside_count']
    return result


def associate_payloads(payload_ids, occurrences, payload_bits):
    return [dict(query=row['query'], pattern=row['pattern'],
                 ids=[(row['pattern'] << payload_bits) | value for value in payload_ids]) for row in occurrences]


def reconstruct(scenario, meta, ordinary, repetition):
    """Rebuild only physical contexts from recorded counts; do not decode or refit."""
    started = time.perf_counter()
    model = scenario.model
    bank = CountBank(scenario, meta['bank'])
    action = Counter(dict(meta['continuation']['initial_refit_action']))
    first = apply_moves(Counter(dict(meta['rollback_action'])), meta['continuation']['initial_refit']['moves'], scenario.k)
    assert first == action
    seen, cache, arrays, calls, logical = set(meta['base_bank']), {}, [], [], []
    maximum_anchor_error, refits_used = 0., 0
    continuation = meta['continuation']
    assert continuation['complete'] and not continuation.get('progress_extra_sweep', False)
    for query_index, row in enumerate(continuation['queries']):
        assert row['query'] == query_index and row['list_size'] == 128
        assert row['pre_action_sha256'] == action_hash(action)
        residual = scenario.y-bank.matrix @ bank.vector(action)
        h = scenario.k-action.total()
        variance = scenario.noise_var+max(h-1, 0)/model.n
        pattern = row['pattern']
        llr = 2*model.amplitudes[pattern]*residual[model.positions[pattern]]/variance
        raw = llr.tobytes()
        assert hashlib.sha256(raw).hexdigest() == row['llr_sha256']
        assert row['context'] == 'raw' and row['restored'] == [] and row['restored_count'] == 0
        assert row['outside_count'] == row['pending'] == h and row['variance'] == variance
        sweep = continuation['sweeps'][row['sweep']]
        sweep_queries = [q for q in continuation['queries'] if q['sweep'] == row['sweep']]
        if query_index == sweep_queries[0]['query']:
            ranking = np.argsort(-np.abs(residual[model.positions]).sum(1), kind='stable')[:min(model.p, scenario.k+5)]
            assert ranking.tolist() == sweep['ranked_patterns']
            assert [q['pattern'] for q in sweep_queries] == sweep['ranked_patterns']
        assert row['cache_hit'] == (raw in cache)
        if raw not in cache:
            call = len(calls)
            cache[raw] = call
            left, right = ordinary[call], repetition[call]
            assert left['query'] == right['query'] == call
            assert left['llr_sha256'] == right['llr_sha256'] == row['llr_sha256']
            assert left['payload_ids'] == right['payload_ids']
            valid, error = metric_check(np.asarray(right['metrics']), np.asarray(left['metrics']))
            assert valid
            maximum_anchor_error = max(maximum_anchor_error, error)
            arrays.append(llr.copy())
            calls.append(dict(call=call, llr_sha256=row['llr_sha256'], payload_ids=left['payload_ids'],
                ordinary_metrics=left['metrics'], repetition_metrics=right['metrics'], occurrences=[]))
        call = cache[raw]
        occurrence = dict(query=query_index, pattern=pattern)
        calls[call]['occurrences'].append(occurrence)
        expected = associate_payloads(calls[call]['payload_ids'], [occurrence], model.b)[0]['ids']
        assert expected == row['ids']
        fresh = sorted(set(expected)-seen)
        assert fresh == row['new_ids']
        seen.update(expected)
        if fresh:
            assert row['refit_index'] == refits_used
            fitted = continuation['refits'][refits_used]
            assert fitted['query'] == query_index and fitted['new_ids'] == fresh and fitted['meta']['converged']
            action = apply_moves(action, fitted['meta']['moves'], scenario.k)
            assert set(action) <= seen
            refits_used += 1
        else:
            assert row['refit_index'] is None
        logical.append(dict(query=query_index, call=call, pattern=pattern, sweep=row['sweep'],
            cache_hit=row['cache_hit'], pre_action_sha256=row['pre_action_sha256'], llr_sha256=row['llr_sha256'],
            ids=row['ids'], new_ids=fresh, refit_index=row['refit_index']))
    assert refits_used == len(continuation['refits'])
    assert len(calls) == len(ordinary) == len(repetition) == continuation['actual_scl_calls']
    assert sorted(seen) == meta['bank'] and normalized(sorted(action.items())) == meta['cancellation_action']
    return np.asarray(arrays).reshape(-1, model.code.n), dict(actual_calls=calls, logical_queries=logical,
        maximum_saved_anchor_metric_error=maximum_anchor_error, complete_chronology_verified=True,
        final_cancellation_action=sorted(action.items()), reconstruction_seconds=time.perf_counter()-started)


def capture(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows, serialization_seconds = [], 0.
    for seed in SEEDS:
        saved = json.loads((OLD/f'frame_{seed}.json').read_text())
        tick = time.perf_counter()
        model, _ = geometry(seed)
        geometry_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter()-tick
        assert labels == saved['labels'] and input_snapshot(scenario) == saved['input_snapshot']
        meta = saved['arms']['reference']['meta']
        replays = saved['replay']['arms']
        llrs, row = reconstruct(scenario, meta, replays['reference']['stage_queries']['continuation'],
                                replays['candidate']['stage_queries']['continuation'])
        assert input_snapshot(scenario) == saved['input_snapshot']
        tick = time.perf_counter()
        with (out/f'frame_{seed}.npz').open('xb') as handle:
            np.savez_compressed(handle, llrs=llrs)
        row.update(seed=seed, frame=0, labels=labels, primary_final_bank=meta['bank'],
            input_snapshot=saved['input_snapshot'], geometry_seconds=geometry_seconds, source_seconds=source_seconds,
            npz_sha256=digest(out/f'frame_{seed}.npz'),
            scope='Paid trajectory reconstruction only; no SCL or new candidate proposal; excluded from query cost.')
        write(out/f'frame_{seed}.json', row)
        serialization_seconds += time.perf_counter()-tick
        rows.append(row)
        print(json.dumps(dict(stage='capture', seed=seed, actual=len(llrs), logical=len(row['logical_queries']))), flush=True)
    assert sum(len(row['actual_calls']) for row in rows) == 2048
    unchanged(manifest)
    summary = dict(passed=True, actual_calls=2048, logical_queries=sum(len(r['logical_queries']) for r in rows),
        geometry_seconds=sum(r['geometry_seconds'] for r in rows), source_seconds=sum(r['source_seconds'] for r in rows),
        reconstruction_seconds=sum(r['reconstruction_seconds'] for r in rows), serialization_seconds=serialization_seconds,
        seconds=time.perf_counter()-started, source_freeze_sha256=digest(out/'source_freeze.json'))
    write(out/'summary.json', summary)
    return summary


def provider_order(index):
    offset = index % len(NAMES)
    order = NAMES[offset:]+NAMES[:offset]
    return order[::-1] if (index//len(NAMES)) % 2 else order


def query_provider(name, code, llr, occurrences, union):
    started = time.perf_counter()
    query = llr
    if name == 'erasure128':
        query = llr.copy()
        query[0] = 0.
    payloads, metrics = code.decode_list(query)
    if name == 'erasure128':
        metrics = metrics + np.logaddexp(0., -llr[0])-np.log(2.)
    decode_seconds = time.perf_counter()-started
    tick = time.perf_counter()
    payload_ids = [integer(payload) for payload in payloads]
    associations = associate_payloads(payload_ids, occurrences, code.payload_bits)
    for row in associations:
        union.update(row['ids'])
    association_seconds = time.perf_counter()-tick
    return dict(payload_ids=payload_ids, metrics=metrics.tolist(), associations=associations,
                decode_seconds=decode_seconds, association_seconds=association_seconds), payloads


def verify_output(code, llr, payloads, result, anchor=None):
    assert len(result['payload_ids']) == len(set(result['payload_ids']))
    assert payloads.shape == (len(result['payload_ids']), code.payload_bits)
    assert np.all((payloads == 0) | (payloads == 1))
    encoded = code.encode(payloads) if len(payloads) else np.empty((0, code.n), dtype=np.uint8)
    direct = np.logaddexp(0., -(1.-2.*encoded)*llr[None, :]).sum(axis=1)
    valid, error = metric_check(np.asarray(result['metrics']), direct)
    assert valid
    if anchor is not None:
        assert result['payload_ids'] == anchor['payload_ids']
        valid, anchor_error = metric_check(np.asarray(result['metrics']), np.asarray(anchor['metrics']))
        assert valid
    else:
        anchor_error = 0.
    return dict(maximum_direct_metric_error=error, maximum_anchor_metric_error=anchor_error)


def bank_observer(labels, primary_bank, unions):
    truth, primary = Counter(labels), set(primary_bank)
    result = {}
    for name in NAMES:
        ids = set(unions[name])
        result[name] = dict(ids=sorted(ids), true_ids=sorted(ids & truth.keys()), false_ids=sorted(ids-truth.keys()),
            novel_true_ids=sorted((ids & truth.keys())-primary),
            primary_plus_query_bank_miss_floor=sum(count for word, count in truth.items() if word not in primary | ids))
    result['shortened128']['novel_absent_erasure_ids'] = sorted(
        set(result['shortened128']['novel_true_ids'])-set(unions['erasure128']))
    result['shortened128']['novel_absent_ordinary512_ids'] = sorted(
        set(result['shortened128']['novel_true_ids'])-set(unions['ordinary512']))
    return result


def run_frame(seed, capture_dir, out, offset):
    captured = json.loads((capture_dir/f'frame_{seed}.json').read_text())
    assert digest(capture_dir/f'frame_{seed}.npz') == captured['npz_sha256']
    with np.load(capture_dir/f'frame_{seed}.npz', allow_pickle=False) as data:
        llrs = data['llrs'].copy()
    assert llrs.shape == (len(captured['actual_calls']), 512)
    codes, setup, unions = {}, {}, {name: set() for name in NAMES}
    for name in provider_order(seed-SEEDS[0]):
        tick = time.perf_counter()
        codes[name] = PROVIDERS[NAMES.index(name)](87, 512, 16, 512 if name == 'ordinary512' else 128)
        setup[name] = time.perf_counter()-tick
    rows, observer_seconds, maximum_error, maximum_anchor_error = [], 0., 0., 0.
    for call, (llr, saved) in enumerate(zip(llrs, captured['actual_calls'], strict=True)):
        raw = llr.tobytes()
        assert saved['call'] == call and hashlib.sha256(raw).hexdigest() == saved['llr_sha256']
        order, results = provider_order(offset+call), {}
        for name in order:
            tick = time.perf_counter()
            result, payloads = query_provider(name, codes[name], llr, saved['occurrences'], unions[name])
            result['wall_seconds'] = time.perf_counter()-tick
            assert result['decode_seconds']+result['association_seconds'] <= result['wall_seconds']
            tick = time.perf_counter()
            anchor = None
            if name in ('ordinary128', 'repetition128'):
                key = 'ordinary_metrics' if name == 'ordinary128' else 'repetition_metrics'
                anchor = dict(payload_ids=saved['payload_ids'], metrics=saved[key])
            checked = verify_output(codes[name], llr, payloads, result, anchor)
            assert llr.tobytes() == raw
            maximum_error = max(maximum_error, checked['maximum_direct_metric_error'])
            maximum_anchor_error = max(maximum_anchor_error, checked['maximum_anchor_metric_error'])
            result.update(checked)
            results[name] = result
            observer_seconds += time.perf_counter()-tick
        rows.append(dict(call=call, llr_sha256=saved['llr_sha256'], order=order,
                         occurrences=saved['occurrences'], providers=results))
        if (call+1) % 25 == 0:
            print(json.dumps(dict(stage='queries', seed=seed, actual=call+1, total=len(llrs))), flush=True)
    tick = time.perf_counter()
    observers = bank_observer(captured['labels'], captured['primary_final_bank'], unions)
    assert not observers['ordinary128']['novel_true_ids'] and not observers['repetition128']['novel_true_ids']
    observer_seconds += time.perf_counter()-tick
    costs = {name: dict(setup_seconds=setup[name],
        decode_seconds=sum(row['providers'][name]['decode_seconds'] for row in rows),
        association_seconds=sum(row['providers'][name]['association_seconds'] for row in rows),
        query_wall_seconds=sum(row['providers'][name]['wall_seconds'] for row in rows)) for name in NAMES}
    for cost in costs.values():
        cost['query_other_seconds'] = cost['query_wall_seconds']-cost['decode_seconds']-cost['association_seconds']
        cost['total_seconds'] = cost['setup_seconds']+cost['query_wall_seconds']
    row = dict(seed=seed, frame=0, actual_calls=len(llrs), logical_queries=len(captured['logical_queries']), queries=rows,
        costs=costs, observers=observers, observer_seconds=observer_seconds,
        maximum_direct_metric_error=maximum_error, maximum_anchor_metric_error=maximum_anchor_error,
        all_occurrences_associated=True, all_original_anchors_verified=True, all_outputs_legal_and_metrics_restored=True,
        original_inputs_unchanged=True, scope='Conditional discovery lists only; no acceptance or count-PUPE action.')
    tick = time.perf_counter()
    write(out/f'frame_{seed}.json', row)
    return row, time.perf_counter()-tick


def summarize(rows):
    if [(row['seed'], row['frame']) for row in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError('Require the complete fixed16-frame panel in seed order')
    costs = {name: sum(row['costs'][name]['total_seconds'] for row in rows) for name in NAMES}
    novel = sorted({word for row in rows for word in row['observers']['shortened128']['novel_true_ids']})
    frames = [row['seed'] for row in rows if row['observers']['shortened128']['novel_true_ids']]
    absent_erasure = sorted({word for row in rows for word in row['observers']['shortened128']['novel_absent_erasure_ids']})
    checks = ('all_occurrences_associated', 'all_original_anchors_verified', 'all_outputs_legal_and_metrics_restored',
              'original_inputs_unchanged')
    gates = dict(all2048_fixed_actual_calls=sum(row['actual_calls'] for row in rows) == 2048,
        all_context_and_output_checks=all(row[key] for row in rows for key in checks),
        two_globally_distinct_new_true_IDs=len(novel) >= 2, two_frames_with_new_true_IDs=len(frames) >= 2,
        one_new_true_ID_absent_frame_erasure_union=len(absent_erasure) >= 1,
        shortened_at_most_twice_repetition_cost=costs['shortened128'] <= 2*costs['repetition128'])
    totals = {name: dict(true_ID_frame_occurrences=sum(len(row['observers'][name]['true_ids']) for row in rows),
        false_ID_frame_occurrences=sum(len(row['observers'][name]['false_ids']) for row in rows),
        novel_true_ID_frame_occurrences=sum(len(row['observers'][name]['novel_true_ids']) for row in rows),
        globally_distinct_novel_true_IDs=sorted({word for row in rows for word in row['observers'][name]['novel_true_ids']}),
        primary_plus_query_bank_miss_floor=sum(row['observers'][name]['primary_plus_query_bank_miss_floor'] for row in rows))
        for name in NAMES}
    return dict(passed=all(gates.values()), gates=gates, costs=costs,
        shortened_to_repetition_ratio=costs['shortened128']/costs['repetition128'], totals=totals,
        new_true_IDs=novel, new_true_ID_frames=frames, new_true_IDs_absent_erasure=absent_erasure,
        new_true_IDs_absent_ordinary512=sorted({word for row in rows for word in
            row['observers']['shortened128']['novel_absent_ordinary512_ids']}),
        actual_calls=sum(row['actual_calls'] for row in rows), logical_queries=sum(row['logical_queries'] for row in rows),
        observer_seconds=sum(row['observer_seconds'] for row in rows),
        maximum_direct_metric_error=max(row['maximum_direct_metric_error'] for row in rows),
        maximum_anchor_metric_error=max(row['maximum_anchor_metric_error'] for row in rows),
        scope='All paid original-policy contexts; conditional query capability and cost only. Repeated contexts/targets '
              'are not independent population observations; query-bank inclusion is not a complete receiver gain.')


def run(out, capture_dir):
    started = time.perf_counter()
    manifest = freeze(out, capture_dir)
    rows, offset, serialization_seconds = [], 0, 0.
    for seed in SEEDS:
        row, serialized = run_frame(seed, capture_dir, out, offset)
        rows.append(row)
        offset += row['actual_calls']
        serialization_seconds += serialized
        print(json.dumps(dict(stage='frame_complete', seed=seed, actual=offset,
                              elapsed_seconds=time.perf_counter()-started)), flush=True)
    summary = summarize(rows)
    unchanged(manifest)
    summary.update(source_freeze_sha256=digest(out/'source_freeze.json'), sources_and_inputs_unchanged=True,
        serialization_seconds=serialization_seconds, seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('capture', 'run'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture', type=Path)
    args = parser.parse_args()
    if args.mode == 'capture':
        if args.capture is not None:
            parser.error('--capture is only valid with --mode run')
        result = capture(args.out)
    else:
        if args.capture is None:
            parser.error('--mode run requires --capture')
        result = run(args.out, args.capture)
    print(json.dumps(result, allow_nan=False), flush=True)
