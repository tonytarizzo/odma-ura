"""Fixed paid-context test of payload rate-one boundary proposals; no receiver or target selection."""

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
from framework.polar_maxlog import MaxLogPolarCode
from framework.polar_rate_one_boundary import RateOneBoundaryPolarCode, ACTUAL_NODES
from framework.polar_repetition_scl import RepetitionPolarCode
import diagnose_shortening as captured_queries
from diagnose_stage_repetition import digest, write

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11/rate_one_boundary'
CAPTURE = BASE.parent/'shortening/capture'
SEEDS = list(range(7001, 7017))
NAMES = ('repetition128', 'ordinary512', 'maxlog128', 'boundary128')
PROVIDERS = (RepetitionPolarCode, PolarCode, MaxLogPolarCode, RateOneBoundaryPolarCode)
SOURCES = list(dict.fromkeys(captured_queries.SOURCES + ['framework/polar_maxlog.py', 'tests/polar_maxlog_test.py',
    'framework/polar_rate_one_boundary.py', 'tests/polar_rate_one_boundary_test.py',
    'jobs/037_polar_tractable/diagnose_rate_one_boundary.py', 'tests/polar_rate_one_boundary_driver_test.py']))


def source_hashes():
    return {name: digest(ROOT/name) for name in SOURCES}


def evidence_hashes():
    paths = [CAPTURE/'summary.json', CAPTURE/'source_freeze.json']
    paths += [CAPTURE/f'frame_{seed}.{suffix}' for seed in SEEDS for suffix in ('json', 'npz')]
    paths += [BASE.parent/'shortening/audit'/name for name in ('outcomes.py', 'outcomes.json')]
    result = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    design = json.loads((BASE/'design.json').read_text())
    for name, sha in design['evidence_sha256'].items():
        assert digest(ROOT/name) == sha
        result[name] = sha
    return result


def freeze(out):
    if out.exists():
        raise FileExistsError(out)
    design = json.loads((BASE/'design.json').read_text())
    assert design['selected_nodes'] == [list(node) for node in ACTUAL_NODES]
    assert design['panel']['seeds'] == SEEDS and design['panel']['actual_calls'] == 2048
    preflight = json.loads((BASE/'pre_main.json').read_text())
    sources, evidence = source_hashes(), evidence_hashes()
    assert preflight['passed'] and preflight['design_sha256'] == digest(BASE/'design.json')
    assert preflight['sources'] == sources and preflight['evidence'] == evidence
    captured = json.loads((CAPTURE/'source_freeze.json').read_text())
    captured_queries.unchanged(captured)
    audit = json.loads((BASE.parent/'shortening/audit/outcomes.json').read_text())
    assert audit['passed']
    out.mkdir(parents=True)
    (out/'design.json').write_bytes((BASE/'design.json').read_bytes())
    for name in SOURCES:
        path = out/'source'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), sources=sources, evidence=evidence,
        design_sha256=digest(BASE/'design.json'), preflight_sha256=digest(BASE/'pre_main.json'))
    write(out/'source_freeze.json', manifest)
    return manifest


def unchanged(manifest):
    assert source_hashes() == manifest['sources'] and evidence_hashes() == manifest['evidence']
    assert digest(BASE/'design.json') == manifest['design_sha256']
    assert digest(BASE/'pre_main.json') == manifest['preflight_sha256']


def provider_order(index):
    offset = index % len(NAMES)
    order = NAMES[offset:]+NAMES[:offset]
    return order[::-1] if (index//len(NAMES)) % 2 else order


def combine(left, right, union):
    result = []
    for a, b in zip(left, right, strict=True):
        if {key: value for key, value in a.items() if key != 'ids'} != {key: value for key, value in b.items() if key != 'ids'}:
            raise ValueError('Query occurrence identities differ')
        ids = sorted(set(a['ids']) | set(b['ids']))
        union.update(ids)
        result.append({**a, 'ids': ids})
    return result


def bank_observer(labels, primary_bank, unions):
    truth, primary = Counter(labels), set(primary_bank)
    result = {}
    for name, union in unions.items():
        ids = set(union)
        result[name] = dict(ids=sorted(ids), true_ids=sorted(ids & truth.keys()), false_ids=sorted(ids-truth.keys()),
            novel_true_ids=sorted((ids & truth.keys())-primary),
            primary_plus_query_bank_miss_floor=sum(count for word, count in truth.items() if word not in primary | ids))
    for name in ('maxlog128', 'ordinary512'):
        result['union'][f'novel_absent_{name}_ids'] = sorted(set(result['union']['novel_true_ids'])-set(unions[name]))
    return result


def run_frame(seed, out, offset):
    captured = json.loads((CAPTURE/f'frame_{seed}.json').read_text())
    assert digest(CAPTURE/f'frame_{seed}.npz') == captured['npz_sha256']
    with np.load(CAPTURE/f'frame_{seed}.npz', allow_pickle=False) as data:
        llrs = data['llrs'].copy()
    assert llrs.shape == (len(captured['actual_calls']), 512)
    codes, setup, unions = {}, {}, {name: set() for name in (*NAMES, 'union')}
    for name in provider_order(seed-SEEDS[0]):
        tick = time.perf_counter()
        codes[name] = PROVIDERS[NAMES.index(name)](87, 512, 16, 512 if name == 'ordinary512' else 128)
        setup[name] = time.perf_counter()-tick
    rows, observer_seconds, union_seconds = [], 0., 0.
    for call, (llr, saved) in enumerate(zip(llrs, captured['actual_calls'], strict=True)):
        raw = llr.tobytes()
        assert saved['call'] == call and hashlib.sha256(raw).hexdigest() == saved['llr_sha256']
        order, results = provider_order(offset+call), {}
        for name in order:
            tick = time.perf_counter()
            result, payloads = captured_queries.query_provider(name, codes[name], llr, saved['occurrences'], unions[name])
            if name == 'boundary128':
                result['work'] = codes[name].last_work
            result['wall_seconds'] = time.perf_counter()-tick
            assert result['decode_seconds']+result['association_seconds'] <= result['wall_seconds']
            tick = time.perf_counter()
            anchor = dict(payload_ids=saved['payload_ids'], metrics=saved['repetition_metrics']) if name == 'repetition128' else None
            result.update(captured_queries.verify_output(codes[name], llr, payloads, result, anchor))
            assert llr.tobytes() == raw
            observer_seconds += time.perf_counter()-tick
            results[name] = result
        tick = time.perf_counter()
        associations = combine(results['repetition128']['associations'], results['boundary128']['associations'], unions['union'])
        union_cost = time.perf_counter()-tick
        union_seconds += union_cost
        rows.append(dict(call=call, llr_sha256=saved['llr_sha256'], order=order, occurrences=saved['occurrences'],
                         providers=results, union_associations=associations, union_seconds=union_cost))
        if (call+1) % 25 == 0:
            print(json.dumps(dict(stage='queries', seed=seed, actual=call+1, total=len(llrs))), flush=True)
    tick = time.perf_counter()
    observers = bank_observer(captured['labels'], captured['primary_final_bank'], unions)
    assert not observers['repetition128']['novel_true_ids']
    observer_seconds += time.perf_counter()-tick
    costs = {name: dict(setup_seconds=setup[name],
        decode_seconds=sum(row['providers'][name]['decode_seconds'] for row in rows),
        association_seconds=sum(row['providers'][name]['association_seconds'] for row in rows),
        query_wall_seconds=sum(row['providers'][name]['wall_seconds'] for row in rows)) for name in NAMES}
    for cost in costs.values():
        cost['total_seconds'] = cost['setup_seconds']+cost['query_wall_seconds']
    costs['union'] = dict(total_seconds=costs['repetition128']['total_seconds']+costs['boundary128']['total_seconds']+union_seconds,
                          extra_union_seconds=union_seconds)
    row = dict(seed=seed, frame=0, actual_calls=len(llrs), logical_queries=len(captured['logical_queries']), queries=rows,
        costs=costs, observers=observers, observer_seconds=observer_seconds, all_context_and_output_checks=True,
        maximum_direct_metric_error=max(p['maximum_direct_metric_error'] for r in rows for p in r['providers'].values()),
        scope='Conditional fixed-trajectory candidate unions; no acceptance or receiver count-PUPE action.')
    tick = time.perf_counter()
    write(out/f'frame_{seed}.json', row)
    return row, time.perf_counter()-tick


def summarize(rows):
    if [(row['seed'], row['frame']) for row in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError('Require the complete fixed16-frame panel in seed order')
    costs = {name: sum(row['costs'][name]['total_seconds'] for row in rows) for name in (*NAMES, 'union')}
    totals = {name: dict(true_ID_frame_occurrences=sum(len(row['observers'][name]['true_ids']) for row in rows),
        false_ID_frame_occurrences=sum(len(row['observers'][name]['false_ids']) for row in rows),
        globally_distinct_novel_true_IDs=sorted({word for row in rows for word in row['observers'][name]['novel_true_ids']}),
        primary_plus_query_bank_miss_floor=sum(row['observers'][name]['primary_plus_query_bank_miss_floor'] for row in rows))
        for name in (*NAMES, 'union')}
    novel = totals['union']['globally_distinct_novel_true_IDs']
    frames = [row['seed'] for row in rows if row['observers']['union']['novel_true_ids']]
    exclusive = {name: sorted({w for row in rows for w in row['observers']['union'][f'novel_absent_{name}_ids']})
                 for name in ('maxlog128', 'ordinary512')}
    exclusive_frames = [row['seed'] for row in rows if row['observers']['union']['novel_absent_ordinary512_ids']]
    mechanism = dict(all2048_fixed_actual_calls=sum(row['actual_calls'] for row in rows) == 2048,
        all_context_and_output_checks=all(row['all_context_and_output_checks'] for row in rows),
        two_globally_distinct_new_true_IDs=len(novel) >= 2, two_frames_with_new_true_IDs=len(frames) >= 2,
        one_new_true_ID_absent_frame_maxlog_union=len(exclusive['maxlog128']) >= 1,
        union_cost_at_most_ordinary512=costs['union'] <= costs['ordinary512'])
    rate = len(novel)*costs['ordinary512'] >= len(totals['ordinary512']['globally_distinct_novel_true_IDs'])*costs['union']
    competitive = dict(union_cost_at_most_ordinary512=mechanism['union_cost_at_most_ordinary512'],
        equal_or_better_discovery_per_paid_second=rate,
        two_512_exclusive_IDs_on_two_frames=len(exclusive['ordinary512']) >= 2 and len(exclusive_frames) >= 2)
    mechanism_pass = all(mechanism.values())
    competitive_pass = competitive['union_cost_at_most_ordinary512'] and (rate or competitive['two_512_exclusive_IDs_on_two_frames'])
    return dict(passed=mechanism_pass and competitive_pass, mechanism_passed=mechanism_pass,
        competitive_passed=competitive_pass, mechanism_gates=mechanism, competitive_gates=competitive,
        costs=costs, totals=totals, novel_true_ID_frames=frames, exclusive_true_IDs=exclusive,
        exclusive_ordinary512_frames=exclusive_frames, actual_calls=sum(row['actual_calls'] for row in rows),
        logical_queries=sum(row['logical_queries'] for row in rows), observer_seconds=sum(row['observer_seconds'] for row in rows),
        maximum_direct_metric_error=max(row['maximum_direct_metric_error'] for row in rows),
        scope='Reused16-frame conditional mechanism and resource gates; bank floors and IDs are not receiver improvements.')


def run(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows, offset, serialization_seconds = [], 0, 0.
    for seed in SEEDS:
        row, serialized = run_frame(seed, out, offset)
        rows.append(row)
        offset += row['actual_calls']
        serialization_seconds += serialized
        print(json.dumps(dict(stage='frame_complete', seed=seed, actual=offset, elapsed_seconds=time.perf_counter()-started)), flush=True)
    result = summarize(rows)
    unchanged(manifest)
    result.update(source_freeze_sha256=digest(out/'source_freeze.json'), sources_and_inputs_unchanged=True,
        serialization_seconds=serialization_seconds, seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.out.resolve()), allow_nan=False), flush=True)
