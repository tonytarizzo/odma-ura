"""Frozen paid-context test of the selected nonlocal parity; no feedback or receiver readout."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_parity_scl import ParityPolarCode
from framework.polar_shortened_scl import ShortenedPolarCode
import diagnose_shortening as captured_queries
from diagnose_stage_repetition import digest, write

EXPLORATION = ROOT/'results/polar_dec35_exploration_2026-11-11'
BASE = EXPLORATION/'algebra/selected_parity'
CAPTURE = EXPLORATION/'shortening/capture'
SEEDS = list(range(7001, 7017))
NAMES = ('ordinary128', 'shortened128', 'ordinary512', 'ordinary4096', 'parity128')
PROVIDERS = (PolarCode, ShortenedPolarCode, PolarCode, PolarCode, ParityPolarCode)
LIST_SIZES = (128, 128, 512, 4096, 128)
SUPPORT = [399, 415, 431, 447, 463, 479, 495, 511]
SOURCES = list(dict.fromkeys(captured_queries.SOURCES + ['framework/polar_parity_scl.py',
    'tests/polar_parity_scl_test.py', 'jobs/037_polar_tractable/diagnose_selected_parity.py',
    'tests/polar_selected_parity_driver_test.py']))
MECHANISM = dict(minimum_globally_distinct_new_true_IDs_absent_primary_final_bank=2,
    minimum_frames_with_new_true_IDs=2, minimum_new_true_IDs_absent_entire_frame_shortened128_union=1,
    minimum_new_true_IDs_absent_entire_frame_ordinary512_union=1,
    paid_ordinary128_plus_parity128_union_cost_at_most_ordinary4096=True,
    all_fixed_contexts_occurrences_and_original_anchors_verified=True,
    all_returned_messages_legal_and_original_metrics_restored=True, all_sources_and_inputs_unchanged=True)


def source_hashes():
    return {name: digest(ROOT/name) for name in SOURCES}


def evidence_hashes():
    paths = [CAPTURE/'summary.json', CAPTURE/'source_freeze.json']
    paths += [CAPTURE/f'frame_{seed}.{suffix}' for seed in SEEDS for suffix in ('json', 'npz')]
    capture_manifest = json.loads((CAPTURE/'source_freeze.json').read_text())
    paths += [CAPTURE/'source'/name for name in capture_manifest['sources']]
    paths += [EXPLORATION/'shortening/audit'/name for name in ('outcomes.py', 'outcomes.json')]
    paths += [BASE/name for name in ('phase_proposal.json', 'declaration.json', 'finite.py', 'finite.json',
        'implementation_freeze.json', 'provider_finite.json', 'provider_finite_attempt01.log')]
    result = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    declared = json.loads((BASE/'implementation_freeze.json').read_text())
    for name, sha in declared['sha256'].items():
        assert digest(ROOT/name) == sha
        result[name] = sha
    return result


def check_design(design):
    assert design['panel']['seeds'] == SEEDS and design['panel']['frame'] == 0
    assert design['selected_check']['input_index'] == 399 and design['selected_check']['list_size'] == 128
    assert design['selected_check']['physical_support'] == SUPPORT
    assert design['mechanism_gates'] == MECHANISM
    assert design['competitive_advancement']['exclusive_ids'] == design['competitive_advancement']['exclusive_frames'] == 2


def freeze(out):
    if out.exists():
        raise FileExistsError(out)
    design = json.loads((BASE/'design.json').read_text())
    check_design(design)
    checked = json.loads((BASE/'pre_main.json').read_text())
    sources, evidence = source_hashes(), evidence_hashes()
    assert checked['passed'] and checked['design_sha256'] == digest(BASE/'design.json')
    assert checked['source_sha256'] == sources and checked['evidence_sha256'] == evidence
    captured, manifest = [json.loads((CAPTURE/name).read_text()) for name in ('summary.json', 'source_freeze.json')]
    assert captured['passed'] and captured['actual_calls'] == 2048
    assert captured['source_freeze_sha256'] == digest(CAPTURE/'source_freeze.json')
    for name, sha in manifest['sources'].items():
        assert digest(CAPTURE/'source'/name) == sha
    assert manifest['sources']['baselines/polar.py'] == sources['baselines/polar.py']
    assert json.loads((EXPLORATION/'shortening/audit/outcomes.json').read_text())['passed']
    assert json.loads((BASE/'finite.json').read_text())['passed']
    assert json.loads((BASE/'provider_finite.json').read_text())['passed']
    out.mkdir(parents=True)
    (out/'design.json').write_bytes((BASE/'design.json').read_bytes())
    for name in SOURCES:
        target = out/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=sources, evidence_sha256=evidence,
        design_sha256=digest(BASE/'design.json'), preflight_sha256=digest(BASE/'pre_main.json'))
    write(out/'source_freeze.json', manifest)
    return manifest


def unchanged(manifest):
    assert source_hashes() == manifest['source_sha256']
    assert evidence_hashes() == manifest['evidence_sha256']
    assert digest(BASE/'design.json') == manifest['design_sha256']
    assert digest(BASE/'pre_main.json') == manifest['preflight_sha256']


def provider_order(index):
    offset = index % len(NAMES)
    rotated = NAMES[offset:]+NAMES[:offset]
    return rotated[::-1] if (index//len(NAMES)) % 2 else rotated


def verify_occurrences(captured):
    calls, logical = captured['actual_calls'], captured['logical_queries']
    expected = [[] for _ in calls]
    for index, row in enumerate(logical):
        assert row['query'] == index and 0 <= row['call'] < len(calls)
        assert row['llr_sha256'] == calls[row['call']]['llr_sha256']
        assert row['cache_hit'] == bool(expected[row['call']])
        expected[row['call']].append(dict(query=index, pattern=row['pattern']))
    for index, row in enumerate(calls):
        assert row['call'] == index and row['occurrences'] == expected[index] and expected[index]
        associations = captured_queries.associate_payloads(row['payload_ids'], row['occurrences'], 87)
        for association in associations:
            assert association['ids'] == logical[association['query']]['ids']


def combine(left, right, union):
    combined = []
    for a, b in zip(left, right, strict=True):
        if {key: value for key, value in a.items() if key != 'ids'} != {key: value for key, value in b.items() if key != 'ids'}:
            raise ValueError('Query occurrence identities differ.')
        ids = sorted(set(a['ids']) | set(b['ids']))
        union.update(ids)
        combined.append({**a, 'ids': ids})
    return combined


def bank_observer(labels, primary_bank, unions):
    truth, primary = Counter(labels), set(primary_bank)
    result = {}
    for name in (*NAMES, 'union'):
        ids = set(unions[name])
        result[name] = dict(ids=sorted(ids), true_ids=sorted(ids & truth.keys()), false_ids=sorted(ids-truth.keys()),
            novel_true_ids=sorted((ids & truth.keys())-primary),
            primary_plus_query_bank_miss_floor=sum(count for word, count in truth.items() if word not in primary | ids))
    for name in ('shortened128', 'ordinary512', 'ordinary4096'):
        result['union'][f'novel_absent_{name}_ids'] = sorted(set(result['union']['novel_true_ids'])-set(unions[name]))
    return result


def run_frame(seed, out, offset):
    captured = json.loads((CAPTURE/f'frame_{seed}.json').read_text())
    assert captured['seed'] == seed and captured['frame'] == 0
    assert captured['complete_chronology_verified']
    assert digest(CAPTURE/f'frame_{seed}.npz') == captured['npz_sha256']
    verify_occurrences(captured)
    with np.load(CAPTURE/f'frame_{seed}.npz', allow_pickle=False) as stored:
        llrs = stored['llrs'].copy()
    assert llrs.dtype == np.float64 and llrs.shape == (len(captured['actual_calls']), 512)
    codes, setup, unions = {}, {}, {}
    for name in provider_order(seed-SEEDS[0]):
        tick = time.perf_counter()
        provider = NAMES.index(name)
        codes[name] = PROVIDERS[provider](87, 512, 16, LIST_SIZES[provider])
        unions[name] = set()
        setup[name] = time.perf_counter()-tick
    tick = time.perf_counter()
    unions['union'] = set()
    union_setup_seconds = time.perf_counter()-tick
    rows, observer_seconds, union_seconds = [], 0., union_setup_seconds
    for index, (llr, saved) in enumerate(zip(llrs, captured['actual_calls'], strict=True)):
        raw = llr.tobytes()
        assert saved['call'] == index and hashlib.sha256(raw).hexdigest() == saved['llr_sha256']
        results, order = {}, provider_order(offset+index)
        for name in order:
            tick = time.perf_counter()
            result, payloads = captured_queries.query_provider(name, codes[name], llr, saved['occurrences'], unions[name])
            if name == 'parity128':
                result['work'] = dict(codes[name].last_metadata)
            result['wall_seconds'] = time.perf_counter()-tick
            assert result['decode_seconds']+result['association_seconds'] <= result['wall_seconds']
            tick = time.perf_counter()
            anchor = dict(payload_ids=saved['payload_ids'], metrics=saved['ordinary_metrics']) if name == 'ordinary128' else None
            result.update(captured_queries.verify_output(codes[name], llr, payloads, result, anchor))
            if name == 'ordinary128':
                result['anchor_metrics_exact'] = bool(np.array_equal(result['metrics'], saved['ordinary_metrics']))
            if name == 'parity128':
                work = result['work']
                assert work['check_index'] == 399 and work['parity_support'] == SUPPORT
                assert work['maximum_paths'] <= 128 and work['returned_candidates'] == len(payloads)
                assert math.isfinite(work['root_log_mass'])
                assert work['normalized_factors'] == work['f_factor_updates']+work['g_factor_updates']
            assert llr.tobytes() == raw
            observer_seconds += time.perf_counter()-tick
            results[name] = result
        tick = time.perf_counter()
        associations = combine(results['ordinary128']['associations'], results['parity128']['associations'], unions['union'])
        paid_union_seconds = time.perf_counter()-tick
        union_seconds += paid_union_seconds
        rows.append(dict(call=index, llr_sha256=saved['llr_sha256'], order=order, occurrences=saved['occurrences'],
            providers=results, union_associations=associations, union_seconds=paid_union_seconds))
        if (index+1) % 25 == 0:
            print(json.dumps(dict(stage='queries', seed=seed, actual=index+1, total=len(llrs))), flush=True)
    tick = time.perf_counter()
    observers = bank_observer(captured['labels'], captured['primary_final_bank'], unions)
    assert not observers['ordinary128']['novel_true_ids']
    observer_seconds += time.perf_counter()-tick
    costs = {name: dict(setup_seconds=setup[name],
        decode_seconds=sum(row['providers'][name]['decode_seconds'] for row in rows),
        association_seconds=sum(row['providers'][name]['association_seconds'] for row in rows),
        query_wall_seconds=sum(row['providers'][name]['wall_seconds'] for row in rows)) for name in NAMES}
    for cost in costs.values():
        cost['query_other_seconds'] = cost['query_wall_seconds']-cost['decode_seconds']-cost['association_seconds']
        cost['total_seconds'] = cost['setup_seconds']+cost['query_wall_seconds']
    costs['union'] = dict(total_seconds=costs['ordinary128']['total_seconds']+costs['parity128']['total_seconds']+union_seconds,
        extra_union_seconds=union_seconds, union_setup_seconds=union_setup_seconds)
    row = dict(seed=seed, frame=0, actual_calls=len(llrs), logical_queries=len(captured['logical_queries']), queries=rows,
        costs=costs, observers=observers, observer_seconds=observer_seconds, all_context_and_output_checks=True,
        all_ordinary_anchor_metrics_exact=all(query['providers']['ordinary128']['anchor_metrics_exact'] for query in rows),
        maximum_direct_metric_error=max((p['maximum_direct_metric_error'] for query in rows for p in query['providers'].values()),
            default=0.),
        scope='Fixed-trajectory conditional candidate unions; no acceptance, cancellation feedback or decoded count-PUPE action.')
    tick = time.perf_counter()
    write(out/f'frame_{seed}.json', row)
    return row, time.perf_counter()-tick


def summarize(rows):
    if [(row['seed'], row['frame']) for row in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError('Require the complete fixed16-frame panel in seed order.')
    for row in rows:
        for name in (*NAMES, 'union'):
            value = row['costs'][name]['total_seconds']
            if not math.isfinite(value) or value <= 0.:
                raise ValueError('Every provider and union must have finite strictly positive paid cost.')
            novel = row['observers'][name]['novel_true_ids']
            if len(novel) != len(set(novel)):
                raise ValueError('Novel full IDs must be distinct within each frame.')
        extra = row['costs']['union']['extra_union_seconds']
        if not math.isfinite(extra) or extra < 0.:
            raise ValueError('Union construction cost must be finite and nonnegative.')
        expected = row['costs']['ordinary128']['total_seconds']+row['costs']['parity128']['total_seconds']+extra
        if row['costs']['union']['total_seconds'] != expected:
            raise ValueError('Paid union must include both complete queries and union construction.')
    costs = {name: sum(row['costs'][name]['total_seconds'] for row in rows) for name in (*NAMES, 'union')}
    if not all(math.isfinite(value) and value > 0. for value in costs.values()):
        raise ValueError('Aggregated paid costs must be finite and strictly positive.')
    totals = {name: dict(true_ID_frame_occurrences=sum(len(row['observers'][name]['true_ids']) for row in rows),
        false_ID_frame_occurrences=sum(len(row['observers'][name]['false_ids']) for row in rows),
        novel_true_ID_frame_occurrences=sum(len(row['observers'][name]['novel_true_ids']) for row in rows),
        globally_distinct_novel_true_IDs=sorted({word for row in rows for word in row['observers'][name]['novel_true_ids']}),
        primary_plus_query_bank_miss_floor=sum(row['observers'][name]['primary_plus_query_bank_miss_floor'] for row in rows))
        for name in (*NAMES, 'union')}
    novel = totals['union']['globally_distinct_novel_true_IDs']
    frames = [row['seed'] for row in rows if row['observers']['union']['novel_true_ids']]
    controls = ('shortened128', 'ordinary512', 'ordinary4096')
    exclusive = {name: sorted({word for row in rows for word in row['observers']['union'][f'novel_absent_{name}_ids']})
                 for name in controls}
    exclusive_frames = {name: [row['seed'] for row in rows if row['observers']['union'][f'novel_absent_{name}_ids']]
                        for name in controls}
    mechanism = dict(all2048_fixed_actual_calls=sum(row['actual_calls'] for row in rows) == 2048,
        all_context_and_output_checks=all(row['all_context_and_output_checks'] for row in rows),
        two_globally_distinct_new_true_IDs=len(novel) >= 2, two_frames_with_new_true_IDs=len(frames) >= 2,
        one_new_true_ID_absent_frame_shortened_union=len(exclusive['shortened128']) >= 1,
        one_new_true_ID_absent_frame_ordinary512_union=len(exclusive['ordinary512']) >= 1,
        paid_union_cost_at_most_ordinary4096=costs['union'] <= costs['ordinary4096'])
    union_count = totals['union']['novel_true_ID_frame_occurrences']
    control_count = totals['ordinary4096']['novel_true_ID_frame_occurrences']
    rate_left, rate_right = union_count*costs['ordinary4096'], control_count*costs['union']
    if not math.isfinite(rate_left) or not math.isfinite(rate_right):
        raise ValueError('Nonfinite competitive cross-product.')
    competitive = dict(equal_or_better_discovery_per_paid_second=rate_left >= rate_right,
        two_4096_exclusive_IDs_on_two_frames=len(exclusive['ordinary4096']) >= 2 and len(exclusive_frames['ordinary4096']) >= 2)
    mechanism_pass, competitive_pass = all(mechanism.values()), any(competitive.values())
    return dict(passed=mechanism_pass and competitive_pass, mechanism_passed=mechanism_pass,
        competitive_passed=competitive_pass, mechanism_gates=mechanism, competitive_gates=competitive,
        competitive_rate_cross_products=dict(union_count_times_control_seconds=rate_left,
            control_count_times_union_seconds=rate_right, union_ID_frame_count=union_count, control_ID_frame_count=control_count),
        costs=costs, totals=totals, novel_true_ID_frames=frames, exclusive_true_IDs=exclusive,
        exclusive_true_ID_frames=exclusive_frames, actual_calls=sum(row['actual_calls'] for row in rows),
        logical_queries=sum(row['logical_queries'] for row in rows), observer_seconds=sum(row['observer_seconds'] for row in rows),
        all_ordinary_anchor_metrics_exact=all(row['all_ordinary_anchor_metrics_exact'] for row in rows),
        maximum_direct_metric_error=max(row['maximum_direct_metric_error'] for row in rows),
        scope='Reused16-frame conditional mechanism and separate competitive gates; no end-to-end receiver or population gain claim.')


def run(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows, offset, serialization_seconds = [], 0, 0.
    for seed in SEEDS:
        row, serialized = run_frame(seed, out, offset)
        rows.append(row)
        offset += row['actual_calls']
        serialization_seconds += serialized
        print(json.dumps(dict(stage='frame_complete', seed=seed, actual=offset, elapsed_seconds=time.perf_counter()-started)),
            flush=True)
    result = summarize(rows)
    unchanged(manifest)
    result.update(source_freeze_sha256=digest(out/'source_freeze.json'), sources_and_inputs_unchanged=True,
        serialization_seconds=serialization_seconds, seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024))
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.out.resolve()), allow_nan=False), flush=True)
