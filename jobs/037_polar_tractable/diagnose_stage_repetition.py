"""Capture every paid rollback/continuation context, then compare fixed original and repetition query providers."""

import argparse
from collections import Counter
import copy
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
from framework.polar_count_feedback import continue_feedback, support_completion
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario, integer
from rollback_frames import geometry, make_frame, native
from rollback_progressive import progressive
from diagnose_native_rate_zero import (NATIVE_KEYS, RecordingMixin, input_snapshot, semantic_signature,
                                       SOURCES as NATIVE_SOURCES)
from diagnose_count_feedback import trace_signature

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11/repetition/stage_extension'
OLD = BASE.parent/'receiver/main'
SEEDS = list(range(6901, 6917))
STAGES = (('rollback', 512), ('continuation', 128))
PROVIDERS = {'reference': PolarCode, 'candidate': RepetitionPolarCode}
SOURCES = NATIVE_SOURCES + ['framework/polar_repetition_scl.py', 'framework/polar_native_repetition.py',
    'framework/polar_all_stage_repetition.py', 'tests/polar_repetition_scl_test.py',
    'tests/polar_all_stage_repetition_test.py', 'jobs/037_polar_tractable/diagnose_stage_repetition.py']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def normalized(value):
    return json.loads(json.dumps(value))


def metric_check(actual, expected):
    if actual.shape != expected.shape:
        return False, None
    error = float(np.max(np.abs(actual-expected))) if len(actual) else 0.
    scale = float(np.max(np.abs(expected))) if len(expected) else 0.
    return error <= 5e-12*(1+scale), error


def sources():
    return {name: digest(ROOT/name) for name in SOURCES}


def evidence():
    paths = [OLD/f'frame_{seed}.json' for seed in SEEDS]
    paths += [OLD/'source_freeze.json', OLD/'summary.json', BASE.parent/'receiver/audit_review.json',
        BASE.parent/'finite_full.json', BASE/'interface_before.json', BASE/'finite.py', BASE/'finite.json',
        BASE/'pre_main.py', BASE/'interface_review.json']
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def freeze(out, *, capture=None):
    if out.exists():
        raise FileExistsError(out)
    design = json.loads((BASE/'design.json').read_text())
    preflight = json.loads((BASE/'pre_main.json').read_text())
    current, inputs = sources(), evidence()
    assert preflight['passed'] and preflight['design_sha256'] == digest(BASE/'design.json')
    assert preflight['source_sha256'] == current and preflight['evidence_sha256'] == inputs
    assert design['panel']['seeds'] == SEEDS and design['timing']['rounds'] == 3
    assert design['gates']['pooled_setup_plus_kernel_ratio_at_most'] == .85
    assert design['gates']['each_list_size_ratio_at_most'] == 1.
    extra = {}
    if capture is not None:
        cap_summary = json.loads((capture/'summary.json').read_text())
        cap_freeze = json.loads((capture/'source_freeze.json').read_text())
        assert cap_summary['passed'] and cap_freeze['sources'] == current and cap_freeze['evidence'] == inputs
        assert cap_summary['source_freeze_sha256'] == digest(capture/'source_freeze.json')
        paths = [capture/'summary.json', capture/'source_freeze.json']
        paths += [capture/f'frame_{s}.{suffix}' for s in SEEDS for suffix in ('json', 'npz')]
        extra = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    out.mkdir(parents=True)
    (out/'design.json').write_bytes((BASE/'design.json').read_bytes())
    for name in SOURCES:
        destination = out/'source'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT/name).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), sources=current, evidence=inputs,
        capture_inputs=extra, design_sha256=digest(BASE/'design.json'), preflight_sha256=digest(BASE/'pre_main.json'))
    write(out/'source_freeze.json', manifest)
    return manifest


def unchanged(manifest):
    assert sources() == manifest['sources'] and evidence() == manifest['evidence']
    assert digest(BASE/'design.json') == manifest['design_sha256']
    for name, sha in manifest['capture_inputs'].items():
        assert digest(ROOT/name) == sha


class RecordedNative(RecordingMixin, RepetitionPolarCode):
    pass


def capture_frame(seed, out):
    started = time.perf_counter()
    saved = json.loads((OLD/f'frame_{seed}.json').read_text())
    expected = saved['arms']['candidate']['meta']
    tick = time.perf_counter()
    model, _ = geometry(seed)
    geometry_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    scenario, labels = make_frame(model, seed, 0)
    source_seconds = time.perf_counter()-tick
    assert labels == saved['labels'] and input_snapshot(scenario) == saved['input_snapshot']
    before = input_snapshot(scenario)
    old_code = model.code
    recorded = RecordedNative(old_code.payload_bits, old_code.n, old_code.crc_bits, old_code.list_size)
    copied_model = copy.copy(model)
    copied_model.code = recorded
    copied = PolarScenario(copied_model, scenario.y, scenario.k, scenario.noise_var, scenario.sampling)
    accepted, nmeta = native(copied)
    assert all(nmeta[key] == expected['native'][key] for key in NATIVE_KEYS)
    prior_native = saved['native_audit']['arms']['candidate']
    assert normalized(sorted(accepted.items())) == prior_native['accepted']
    assert len(recorded.trace) == len(prior_native['queries'])
    maximum_native_error = 0.
    for (raw, words, metrics), previous in zip(recorded.trace, prior_native['queries'], strict=True):
        assert hashlib.sha256(raw).hexdigest() == previous['llr_sha256']
        assert [integer(w) for w in words] == previous['payload_ids']
        valid, error = metric_check(metrics, np.asarray(previous['metrics']))
        assert valid
        maximum_native_error = max(maximum_native_error, error)
    instances = []

    class RecordedQuery(RecordingMixin, PolarCode):
        def __init__(self, *args):
            super().__init__(*args)
            instances.append(self)

    initial, fresh, batches, rollback_seconds = progressive(copied, list(accepted), nmeta['valid_ids'], 'ungated',
                                                          code_factory=RecordedQuery)
    assert normalized(sorted(initial.items())) == expected['rollback_action']
    assert normalized(batches) == expected['rollback_batches']
    base = set(nmeta['valid_ids']) | fresh | set(initial)
    assert sorted(base) == expected['base_bank']
    cancellation, bank, cmeta = continue_feedback(copied, initial, base, memoize=True, code_factory=RecordedQuery)
    assert normalized(trace_signature(cmeta)) == normalized(trace_signature(expected['continuation']))
    assert normalized(sorted(cancellation.items())) == expected['cancellation_action'] and sorted(bank) == expected['bank']
    done, completion = support_completion(copied, cancellation, bank)
    meta = dict(native=nmeta, rollback_batches=batches, rollback_action=sorted(initial.items()), base_bank=sorted(base),
        bank=sorted(bank), cancellation_action=sorted(cancellation.items()), continuation=cmeta, support_completion=completion,
        complete_support=True, complete=cmeta['complete'])
    assert normalized(semantic_signature(meta)) == normalized(semantic_signature(expected))
    assert normalized(sorted(done.items())) == saved['arms']['candidate']['action']
    assert input_snapshot(scenario) == before and type(scenario.model.code) is PolarCode
    assert [code.list_size for code in instances] == [512, 128]
    stages, arrays = {}, {}
    for stage, size, code in zip(('rollback', 'continuation'), (512, 128), instances, strict=True):
        trace = code.trace
        if stage == 'rollback':
            assert len(trace) == 32
            patterns = [p for b in batches for p in b['patterns']]
            query_indices = list(range(32))
            found = set()
            for j, batch in enumerate(batches):
                batch_ids = {model.word(patterns[i], p) for i in range(8*j, 8*j+8) for p in trace[i][1]}
                assert sorted(batch_ids-found) == batch['new_ids']
                found.update(batch_ids)
            assert found == fresh
        else:
            actual, cache, query_indices, patterns = 0, {}, [], []
            for q in cmeta['queries']:
                if not q['cache_hit']:
                    raw, words, metrics = trace[actual]
                    assert hashlib.sha256(raw).hexdigest() == q['llr_sha256']
                    assert [model.word(q['pattern'], p) for p in words] == q['ids']
                    assert raw not in cache
                    cache[raw] = words
                    query_indices.append(q['query'])
                    patterns.append(q['pattern'])
                    actual += 1
                else:
                    matches = [words for raw, words in cache.items() if hashlib.sha256(raw).hexdigest() == q['llr_sha256']]
                    assert len(matches) == 1 and [model.word(q['pattern'], p) for p in matches[0]] == q['ids']
            assert actual == len(trace) == cmeta['actual_scl_calls']
        offsets = np.cumsum([0]+[len(t[1]) for t in trace], dtype=np.int64)
        arrays[stage+'_llrs'] = np.stack([np.frombuffer(t[0], dtype=np.float64) for t in trace])
        arrays[stage+'_payloads'] = np.concatenate([t[1] for t in trace], axis=0)
        arrays[stage+'_metrics'] = np.concatenate([t[2] for t in trace])
        arrays[stage+'_offsets'] = offsets
        stages[stage] = dict(list_size=size, calls=len(trace), queries=[dict(call=i, query=q, pattern=p,
            llr_sha256=hashlib.sha256(raw).hexdigest(), payload_ids=[integer(w) for w in words])
            for i, (q, p, (raw, words, metrics)) in enumerate(zip(query_indices, patterns, trace, strict=True))])
    tick = time.perf_counter()
    with (out/f'frame_{seed}.npz').open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    serialization_seconds = time.perf_counter()-tick
    row = dict(seed=seed, frame=0, all_default_and_native_traces_identical=True, original_inputs_unchanged=True,
        stages=stages, initial_accepted_in_insertion_order=list(accepted), native=nmeta,
        maximum_native_metric_error=maximum_native_error, rollback_batches=batches,
        rollback_action=sorted(initial.items()), progressive_found=sorted(fresh), base_bank=sorted(base),
        continuation=cmeta, cancellation_action=sorted(cancellation.items()), completed_action=sorted(done.items()),
        bank=sorted(bank), geometry_seconds=geometry_seconds, source_seconds=source_seconds,
        rollback_seconds=rollback_seconds, completion_seconds=completion['seconds'],
        npz_sha256=digest(out/f'frame_{seed}.npz'), serialization_seconds=serialization_seconds,
        seconds=time.perf_counter()-started, scope='Instrumented reconstruction/capture only; excluded from kernel timings.')
    write(out/f'frame_{seed}.json', row)
    return row


def capture(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows = []
    for seed in SEEDS:
        rows.append(capture_frame(seed, out))
        print(json.dumps(dict(stage='capture_complete', seed=seed, seconds=time.perf_counter()-started)), flush=True)
    counts = {stage: sum(r['stages'][stage]['calls'] for r in rows) for stage, _ in STAGES}
    assert counts == {'rollback': 512, 'continuation': 1876}
    assert sum(len(r['continuation']['queries']) for r in rows) == 2205
    unchanged(manifest)
    result = dict(passed=True, frames=16, actual_calls=counts, continuation_logical_queries=2205,
        elapsed_seconds=time.perf_counter()-started, maximum_native_metric_error=max(r['maximum_native_metric_error'] for r in rows),
        source_freeze_sha256=digest(out/'source_freeze.json'), sources_and_evidence_unchanged=True,
        scope='All saved contexts reconstructed with original query provider, all saved default traces verified. '
              'No optimized query outcomes yet; these costs are capture observers, not comparative receiver costs.')
    write(out/'summary.json', result)
    print(json.dumps(result), flush=True)


def compare_result(words, metrics, expected_words, expected_metrics):
    same = np.array_equal(words, expected_words)
    valid, error = metric_check(metrics, expected_metrics) if same else (False, None)
    return dict(same_ordered_payloads=same, metrics_ok=valid, maximum_metric_error=error,
                payload_ids=[integer(p) for p in words], metrics=metrics.tolist())


def benchmark(captured, out):
    started = time.perf_counter()
    manifest = freeze(out, capture=captured)
    totals = {name: {stage: 0. for stage, _ in STAGES} for name in PROVIDERS}
    ordered_differences = metric_failures = 0
    maximum_error = warmup_seconds = observer_seconds = 0.
    rows = []
    for index, seed in enumerate(SEEDS):
        tick = time.perf_counter()
        frame = json.loads((captured/f'frame_{seed}.json').read_text())
        assert digest(captured/f'frame_{seed}.npz') == frame['npz_sha256']
        with np.load(captured/f'frame_{seed}.npz', allow_pickle=False) as bank:
            data = {name: bank[name].copy() for name in bank.files}
        for stage, _ in STAGES:
            for llr, q in zip(data[stage+'_llrs'], frame['stages'][stage]['queries'], strict=True):
                assert hashlib.sha256(llr.tobytes()).hexdigest() == q['llr_sha256']
        observer_seconds += time.perf_counter()-tick
        for stage_index, (stage, size) in enumerate(STAGES):
            llrs, offsets = data[stage+'_llrs'], data[stage+'_offsets']
            words, metrics = data[stage+'_payloads'], data[stage+'_metrics']
            tick = time.perf_counter()
            for provider in PROVIDERS.values():
                code = provider(87, 512, 16, size)
                for llr in llrs[:8]:
                    code.decode_list(llr)
            warmup_seconds += time.perf_counter()-tick
            for repeat in range(3):
                order = tuple(PROVIDERS) if (index+stage_index+repeat) % 2 == 0 else tuple(PROVIDERS)[::-1]
                arms = {}
                for name in order:
                    tick = time.perf_counter()
                    code = PROVIDERS[name](87, 512, 16, size)
                    setup_seconds = time.perf_counter()-tick
                    queries, query_seconds = [], 0.
                    for call, llr in enumerate(llrs):
                        tick = time.perf_counter()
                        got_words, got_metrics = code.decode_list(llr)
                        elapsed = time.perf_counter()-tick
                        query_seconds += elapsed
                        tick = time.perf_counter()
                        assert hashlib.sha256(llr.tobytes()).hexdigest() == frame['stages'][stage]['queries'][call]['llr_sha256']
                        a, b = offsets[call:call+2]
                        checked = compare_result(got_words, got_metrics, words[a:b], metrics[a:b])
                        ordered_differences += not checked['same_ordered_payloads']
                        metric_failures += not checked['metrics_ok']
                        if checked['maximum_metric_error'] is not None:
                            maximum_error = max(maximum_error, checked['maximum_metric_error'])
                        queries.append(dict(call=call, seconds=elapsed, **checked))
                        observer_seconds += time.perf_counter()-tick
                    arms[name] = dict(setup_seconds=setup_seconds, query_seconds=query_seconds,
                        total_seconds=setup_seconds+query_seconds, queries=queries)
                    totals[name][stage] += setup_seconds+query_seconds
                row = dict(seed=seed, stage=stage, list_size=size, round=repeat, order=order, arms=arms)
                write(out/f'frame_{seed}_{stage}_round_{repeat}.json', row)
                rows.append(row)
        print(json.dumps(dict(seed=seed, stage='all_three_rounds_complete', elapsed_seconds=time.perf_counter()-started)), flush=True)
    unchanged(manifest)
    overall = {name: sum(stages.values()) for name, stages in totals.items()}
    by_stage = {stage: totals['candidate'][stage]/totals['reference'][stage] for stage, _ in STAGES}
    ratio = overall['candidate']/overall['reference']
    gates = dict(zero_ordered_differences=ordered_differences == 0, all_metrics_within_tolerance=metric_failures == 0,
        pooled_fifteen_percent_saving=ratio <= .85, neither_list_size_slower=all(r <= 1. for r in by_stage.values()),
        all_contexts_and_rounds=len(rows) == 16*2*3, unchanged_sources_and_inputs=True)
    result = dict(passed=all(gates.values()), gates=gates, setup_plus_kernel_seconds=totals, pooled_seconds=overall,
        pooled_ratio=ratio, ratios_by_stage=by_stage, rows=len(rows), actual_queries_per_provider_per_round=2388,
        ordered_differences=ordered_differences, metric_failures=metric_failures, maximum_metric_error=maximum_error,
        warmup_seconds=warmup_seconds, observer_seconds=observer_seconds, elapsed_seconds=time.perf_counter()-started,
        source_freeze_sha256=digest(out/'source_freeze.json'),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
        scope='All paid rollback512/continuation128 query contexts; code construction and returned decode_list '
              'reconstruction charged. Capture/geometry/observers are separate. No fresh complete-receiver saving '
              'or universal finite-precision equivalence is established; retain all finite tie counterexamples.')
    write(out/'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture-out', type=Path)
    parser.add_argument('--captured', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.capture_out is not None and args.captured is None and args.out is None:
        capture(args.capture_out.resolve())
    elif args.capture_out is None and args.captured is not None and args.out is not None:
        benchmark(args.captured.resolve(), args.out.resolve())
    else:
        parser.error('Use --capture-out DIR, or --captured DIR --out DIR')
