"""Fresh paired complete-receiver cost validation of repetition collapse at all three SCL stages."""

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
from framework.polar_all_stage_repetition import run as candidate
from framework.polar_count_feedback import continue_feedback, support_completion
from framework.polar_native_repetition import run as reference
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario, integer
from rollback_frames import geometry, make_frame, native
from rollback_progressive import progressive
from diagnose_full_pattern import evaluate
from diagnose_native_rate_zero import RecordingMixin, input_snapshot, semantic_signature
from diagnose_stage_repetition import SOURCES as STAGE_SOURCES, digest, metric_check, normalized, write

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11/repetition/stage_extension/receiver'
SEEDS = list(range(7001, 7017))
STAGES = ('native', 'rollback', 'continuation')
NAMES = ('reference', 'candidate')
SOURCES = STAGE_SOURCES + ['jobs/037_polar_tractable/diagnose_all_stage_repetition.py',
                          'tests/polar_all_stage_receiver_test.py']


class RecordedNative(RecordingMixin, RepetitionPolarCode):
    pass


def recorded_receiver(scenario, *, all_stages):
    started = time.perf_counter()
    original = scenario.model.code
    code = RecordedNative(original.payload_bits, original.n, original.crc_bits, original.list_size)
    model = copy.copy(scenario.model)
    model.code = code
    copied = PolarScenario(model, scenario.y, scenario.k, scenario.noise_var, scenario.sampling)
    instances = []
    provider = RepetitionPolarCode if all_stages else PolarCode

    class RecordedQuery(RecordingMixin, provider):
        def __init__(self, *args):
            super().__init__(*args)
            instances.append(self)

    accepted, native_meta = native(copied)
    initial, fresh, batches, rollback_seconds = progressive(copied, list(accepted), native_meta['valid_ids'], 'ungated',
                                                          code_factory=RecordedQuery)
    base = set(native_meta['valid_ids']) | fresh | set(initial)
    cancellation, bank, continuation = continue_feedback(copied, initial, base, memoize=True, code_factory=RecordedQuery,
                                                        progress_extra_sweep=False)
    action, completion = support_completion(copied, cancellation, bank)
    assert [instance.list_size for instance in instances] == [512, 128]
    assert len(instances[0].trace) == 32 and len(instances[1].trace) == continuation['actual_scl_calls']
    meta = dict(native=native_meta, rollback_seconds=rollback_seconds, rollback_batches=batches,
        rollback_action=sorted(initial.items()), base_bank=sorted(base), bank=sorted(bank),
        cancellation_action=sorted(cancellation.items()), continuation=continuation, support_completion=completion,
        complete_support=True, complete=continuation['complete'])
    return dict(action=sorted(action.items()), meta=meta, seconds=time.perf_counter()-started,
        native_accepted_in_insertion_order=list(accepted)), dict(native=code.trace, rollback=instances[0].trace,
                                                                continuation=instances[1].trace)


def compare_traces(left, right):
    same_inputs = same_payloads = len(left) == len(right)
    metrics_ok, maximum = True, 0.
    differences = []
    for index in range(max(len(left), len(right))):
        if index >= min(len(left), len(right)):
            differences.append(dict(query=index, missing_arm='reference' if index >= len(left) else 'candidate'))
            metrics_ok = False
            continue
        a, b = left[index], right[index]
        inputs_equal, words_equal = a[0] == b[0], np.array_equal(a[1], b[1])
        same_inputs &= inputs_equal
        same_payloads &= words_equal
        valid, error = metric_check(b[2], a[2]) if inputs_equal and words_equal else (False, None)
        metrics_ok &= valid
        if error is not None:
            maximum = max(maximum, error)
        if not inputs_equal or not words_equal or not valid:
            differences.append(dict(query=index, same_llr_bytes=inputs_equal, same_ordered_payloads=words_equal,
                                    metrics_ok=valid, maximum_metric_error=error))
    return dict(same_query_count=len(left) == len(right), same_llr_bytes=bool(same_inputs),
        same_ordered_payloads=bool(same_payloads), metrics_within_tolerance=bool(metrics_ok),
        maximum_metric_error=maximum, differences=differences, queries_reference=len(left), queries_candidate=len(right))


def compare_receivers(scenario, arms):
    before, original_model, original_code = input_snapshot(scenario), scenario.model, scenario.model.code
    records, traces = {}, {}
    for name in NAMES:
        record, trace = recorded_receiver(scenario, all_stages=name == 'candidate')
        record['matches_timed_action'] = normalized(record['action']) == normalized(arms[name]['action'])
        record['matches_timed_semantics'] = normalized(semantic_signature(record['meta'])) == normalized(
            semantic_signature(arms[name]['meta']))
        record['caller_unchanged'] = (scenario.model is original_model and scenario.model.code is original_code
                                      and input_snapshot(scenario) == before)
        records[name], traces[name] = record, trace
    tick = time.perf_counter()
    stages = {stage: compare_traces(traces['reference'][stage], traces['candidate'][stage]) for stage in STAGES}
    for name in NAMES:
        records[name]['stage_queries'] = {stage: [dict(query=index, llr_sha256=hashlib.sha256(raw).hexdigest(),
            payload_ids=[integer(p) for p in words], metrics=metrics.tolist())
            for index, (raw, words, metrics) in enumerate(traces[name][stage])] for stage in STAGES}
    stage_flags = ('same_query_count', 'same_llr_bytes', 'same_ordered_payloads', 'metrics_within_tolerance')
    checks = dict(all_replay_actions_match_timed=all(r['matches_timed_action'] for r in records.values()),
        all_replay_semantics_match_timed=all(r['matches_timed_semantics'] for r in records.values()),
        replay_callers_unchanged=all(r['caller_unchanged'] for r in records.values()),
        all_actual_inputs_and_ordered_lists_identical=all(s[k] for s in stages.values() for k in stage_flags))
    return dict(arms=records, stages=stages, checks=checks, comparison_serialization_seconds=time.perf_counter()-tick,
        maximum_metric_error=max(stage['maximum_metric_error'] for stage in stages.values()),
        scope='Two separate instrumented complete receiver reconstructions, excluded from comparative receiver cost. '
              'Actual decoder-call byte strings and ordered outputs compared directly in memory. Full logical cached '
              'continuation contexts/actions remain part of the semantic signature.')


def source_hashes():
    return {name: digest(ROOT/name) for name in SOURCES}


def evidence_hashes():
    phase = BASE.parent
    paths = [phase/name for name in ('design.json', 'interface_before.json', 'interface_review.json', 'finite.py',
                                    'finite.json', 'pre_main.py', 'pre_main.json')]
    paths += [phase/'capture'/name for name in ('summary.json', 'source_freeze.json')]
    paths += [phase/'capture'/f'frame_{seed}.{suffix}' for seed in range(6901, 6917) for suffix in ('json', 'npz')]
    paths += [phase/'development'/name for name in ('summary.json', 'source_freeze.json')]
    paths += [phase/'audit'/name for name in ('outcomes.py', 'outcomes.json')]
    paths += [phase/'development'/f'frame_{seed}_{stage}_round_{repeat}.json'
              for seed in range(6901, 6917) for stage in ('rollback', 'continuation') for repeat in range(3)]
    paths += [phase.parent/'finite_full.json', BASE/'helper_smoke.py', BASE/'helper_smoke.json', BASE/'pre_main.py',
              BASE/'review.json']
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def freeze(out):
    if out.exists():
        raise FileExistsError(out)
    design = json.loads((BASE/'design.json').read_text())
    checked = json.loads((BASE/'pre_main.json').read_text())
    assert checked['passed'] and checked['design_sha256'] == digest(BASE/'design.json')
    assert checked['source_sha256'] == source_hashes() and checked['evidence_sha256'] == evidence_hashes()
    assert design['panel']['seeds'] == SEEDS and design['panel']['frame'] == 0
    assert design['gates']['pooled_geometry_inclusive_receiver_ratio_at_most'] == .97
    assert design['gates']['candidate_faster_frames_at_least'] == 12
    assert json.loads((BASE.parent/'development/summary.json').read_text())['passed']
    assert json.loads((BASE.parent/'audit/outcomes.json').read_text())['passed']
    out.mkdir(parents=True)
    (out/'design.json').write_bytes((BASE/'design.json').read_bytes())
    for name in SOURCES:
        path = out/'source'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), sources=source_hashes(), evidence=evidence_hashes(),
        design_sha256=digest(BASE/'design.json'), preflight_sha256=digest(BASE/'pre_main.json'))
    write(out/'source_freeze.json', manifest)
    return manifest


def summarize(rows):
    if [(r['seed'], r['frame']) for r in rows] != [(seed, 0) for seed in SEEDS]:
        raise ValueError('Require the complete fixed16-frame panel in seed order')
    costs = {name: sum(r['receiver_with_geometry_seconds'][name] for r in rows) for name in NAMES}
    faster = [r['seed'] for r in rows if r['receiver_with_geometry_seconds']['candidate'] <
              r['receiver_with_geometry_seconds']['reference']]
    totals = {name: {key: sum(r['metrics'][name][key] for r in rows) for key in
        ('matched_copies', 'misses', 'false_copies', 'output_copies', 'multiplicity_capable_oracle_bank_miss_floor')}
        for name in NAMES}
    fits = [fit for r in rows for name in NAMES for fit in [r['arms'][name]['meta']['continuation']['initial_refit'],
        *[refit['meta'] for refit in r['arms'][name]['meta']['continuation']['refits']]]]
    gates = dict(all16_complete=all(r['arms'][name]['meta']['complete'] for r in rows for name in NAMES),
        all_count_refits_converged=all(fit['converged'] for fit in fits),
        identical_full_receiver_semantics=all(r['identical_receiver_semantics'] for r in rows),
        all_replay_inputs_lists_metrics_and_signatures=all(all(r['replay']['checks'].values()) for r in rows),
        original_caller_inputs_unchanged=all(all(r['original_inputs_unchanged'].values()) for r in rows),
        three_percent_complete_receiver_saving=costs['candidate'] <= .97*costs['reference'],
        candidate_faster_at_least12_frames=len(faster) >= 12)
    return dict(passed=all(gates.values()), gates=gates, totals=totals, receiver_with_geometry_seconds=costs,
        ratio=costs['candidate']/costs['reference'], candidate_faster_frames=len(faster), candidate_faster_seeds=faster,
        replay_seconds=sum(r['replay']['arms'][name]['seconds'] for r in rows for name in NAMES),
        replay_comparison_serialization_seconds=sum(r['replay']['comparison_serialization_seconds'] for r in rows),
        maximum_metric_error=max(r['replay']['maximum_metric_error'] for r in rows),
        actual_query_pairs_by_stage={stage: sum(r['replay']['stages'][stage]['queries_reference'] for r in rows)
                                    for stage in STAGES},
        finite_caveat=dict(prior_rate_zero_vs_repetition_ordered=17, prior_first_changes=2,
            original_vs_repetition_list512_ordered=18, list512_first_changes=3, support_changes_in_both=0),
        scope='Fresh paired complete-receiver computation comparison against native-only REP. The fixed3-sweep '
              'search, source and decision remain common; no additional accuracy or universal floating-equivalence claim.')


def main(out):
    started = time.perf_counter()
    manifest = freeze(out)
    rows = []
    for seed in SEEDS:
        tick = time.perf_counter()
        model, balance = geometry(seed)
        geometry_seconds = time.perf_counter()-tick
        tick = time.perf_counter()
        scenario, labels = make_frame(model, seed, 0)
        source_seconds = time.perf_counter()-tick
        original_model, original_code = scenario.model, scenario.model.code
        before = input_snapshot(scenario)
        arms, unchanged = {}, {}
        order = NAMES if seed % 2 else NAMES[::-1]
        for name in order:
            tick = time.perf_counter()
            counts, meta = (reference if name == 'reference' else candidate)(scenario)
            wall = time.perf_counter()-tick
            arms[name] = dict(action=sorted(counts.items()), meta=meta, wall_seconds=wall)
            unchanged[name] = (scenario.model is original_model and scenario.model.code is original_code
                               and input_snapshot(scenario) == before)
            print(json.dumps(dict(seed=seed, stage='timed_arm_complete', arm=name, seconds=wall)), flush=True)
        tick = time.perf_counter()
        identical = (arms['reference']['action'] == arms['candidate']['action'] and
            semantic_signature(arms['reference']['meta']) == semantic_signature(arms['candidate']['meta']))
        verification_seconds = time.perf_counter()-tick
        replay = compare_receivers(scenario, arms)
        tick = time.perf_counter()
        metrics = {name: evaluate(Counter(dict(arm['action'])), arm['meta']['bank'], labels, scenario.k)
                   for name, arm in arms.items()}
        observer_seconds = time.perf_counter()-tick
        row = dict(seed=seed, frame=0, labels=labels, balance=balance, order=order,
            geometry_seconds=geometry_seconds, source_seconds=source_seconds, input_snapshot=before,
            arms=arms, metrics=metrics, original_inputs_unchanged=unchanged, identical_receiver_semantics=identical,
            verification_seconds=verification_seconds, truth_observer_seconds=observer_seconds, replay=replay,
            receiver_with_geometry_seconds={name: geometry_seconds+arm['wall_seconds'] for name, arm in arms.items()})
        write(out/f'frame_{seed}.json', row)
        rows.append(row)
        print(json.dumps(dict(seed=seed, stage='frame_complete', identical=identical,
            replay_checks=replay['checks'], elapsed_seconds=time.perf_counter()-started)), flush=True)
    assert source_hashes() == manifest['sources'] and evidence_hashes() == manifest['evidence']
    assert digest(BASE/'design.json') == manifest['design_sha256']
    result = summarize(rows)
    result.update(all_sources_and_evidence_unchanged=True, source_freeze_sha256=digest(out/'source_freeze.json'),
        elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024))
    write(out/'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out.resolve())
