"""Frozen exterior-magnitude h=2 proposals with global historical residuals and common count readout."""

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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rollback_frames import geometry, make_frame
from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_exterior_magnitude import ExteriorMagnitude

SEEDS = list(range(6501, 6533)) + list(range(6601, 6633))
MODES = ('gaussian128', 'exterior128', 'gaussian512')
SOURCES = ['jobs/037_polar_tractable/diagnose_exterior_magnitude.py', 'jobs/037_polar_tractable/rollback_frames.py',
    'framework/polar_exterior_magnitude.py', 'framework/polar_one_outside.py', 'tests/polar_exterior_magnitude_test.py', 'framework/polar_count_cavity.py',
    'framework/polar_count_feedback.py', 'framework/polar_full_pattern.py', 'framework/polar_tractable.py',
    'baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py', 'uv.lock', 'pyproject.toml']
FINITE_ARTIFACTS = ['results/polar_dec35_exploration_2026-11-11/algebra/exterior_magnitude_finite.py',
    'results/polar_dec35_exploration_2026-11-11/algebra/exterior_magnitude_finite.json',
    'results/polar_dec35_exploration_2026-11-11/algebra/exterior_magnitude_review.py',
    'results/polar_dec35_exploration_2026-11-11/algebra/exterior_magnitude_review.json']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def source_path(seed):
    folder = 'polar_continued_largeB_2026-11-11/raw_confirmation' if seed < 6600 else 'polar_count_feedback_2026-11-11/main'
    return ROOT / 'results' / folder / f'frame_{seed}.json'


def primary_of(saved):
    return saved['arms']['raw128' if saved['seed'] < 6600 else 'reference']


def historical_contexts(scenario, saved):
    """All historical h=2 raw queries; replay only recorded actions, never proposal outcomes."""
    started = time.perf_counter()
    primary = primary_of(saved)
    meta = primary['meta']
    bank = CountBank(scenario, saved['initial_bank'])
    action, initial_fit = bank.refit(Counter(dict(saved['rollback_action'])), max_moves=2000)
    if action != Counter(dict(meta['initial_refit_action'])) or initial_fit['moves'] != meta['initial_refit']['moves']:
        raise AssertionError('Recomputed initial refit disagrees with the saved action or moves')

    def verify_fit(record):
        if (not record['converged'] or record['bank_size'] != len(bank.words)
                or record['outside_count'] != scenario.k-action.total()
                or abs(bank.objective(bank.vector(action))-record['final_objective']) > 1e-7):
            raise AssertionError('Historical fit support, outside count or original-y objective disagrees')

    verify_fit(meta['initial_refit'])
    result, raw_indices, raw_keys = [], {}, []
    for query in meta['queries']:
        if query['pre_action_sha256'] != action_hash(action) or query['outside_count'] != scenario.k - action.total():
            raise AssertionError('Recorded action chronology differs')
        if query['outside_count'] == 2:
            if query['context'] != 'raw' or query['restored']:
                raise AssertionError('Require the declared raw h=2 context')
            raw = scenario.y - bank.matrix @ bank.vector(action)
            local = raw[scenario.model.positions[query['pattern']]].copy()
            gaussian = 2 * scenario.model.amplitudes[query['pattern']] * local / (scenario.noise_var + 1/scenario.model.n)
            if hashlib.sha256(gaussian.tobytes()).hexdigest() != query['llr_sha256']:
                raise AssertionError('Reconstructed Gaussian LLR differs from the saved query')
            raw_bytes = raw.tobytes()
            if raw_bytes not in raw_indices:
                raw_indices[raw_bytes] = len(raw_keys)
                raw_keys.append(raw_bytes)
            state = raw_indices[raw_bytes]
            canonical = raw_keys[state]
            result.append(dict(query=query['query'], pattern=query['pattern'], raw=local, bank=tuple(bank.words),
                               global_raw=np.frombuffer(canonical, dtype=np.float64), raw_state_id=state,
                               global_raw_bytes=canonical, global_raw_sha256=hashlib.sha256(canonical).hexdigest(),
                               action_sha256=query['pre_action_sha256'], gaussian=gaussian, old_ids=query['ids']))
        fresh, _ = bank.extend(query['ids'])
        if fresh != query['new_ids'] or bool(fresh) != (query['refit_index'] is not None):
            raise AssertionError('Historical new-ID bank extension disagrees')
        if query['refit_index'] is not None:
            fit = meta['refits'][query['refit_index']]['meta']
            if not fit['converged']:
                raise AssertionError('Historical fit was incomplete')
            for move in fit['moves']:
                if move['old'] is not None:
                    action[move['old']] -= 1
                if move['new'] is not None:
                    action[move['new']] += 1
            action = +action
            verify_fit(fit)
    if action != Counter(dict(primary['action'])) or set(bank.words) != set(primary['bank']):
        raise AssertionError('Reconstructed terminal action or bank differs')
    return result, dict(seconds=time.perf_counter()-started, count_bank_construction_seconds=bank.construction_seconds,
        count_bank_sparse_bytes=bank.matrix.data.nbytes+bank.matrix.indices.nbytes+bank.matrix.indptr.nbytes,
        global_raw_states=len(raw_keys), global_raw_bytes=sum(map(len, raw_keys)),
        global_raw_state_sha256=[hashlib.sha256(key).hexdigest() for key in raw_keys],
        raw_storage_scope='Exact complete byte strings interned once per state; arrays are read-only views of those bytes.')


def run_arm(scenario, contexts, terminal, primary_bank, mode):
    started = time.perf_counter()
    if mode not in MODES:
        raise ValueError('Undeclared arm')
    tick = time.perf_counter()
    code = PolarCode(scenario.model.b, scenario.model.code.n, scenario.model.code.crc_bits,
                     512 if mode == 'gaussian512' else 128)
    if not np.array_equal(code.information, scenario.model.code.information):
        raise AssertionError('Query code differs from original encoder')
    code_seconds = time.perf_counter()-tick
    provider = ExteriorMagnitude(scenario.model, scenario.noise_var) if mode == 'exterior128' else None
    cache, rows, found = {}, [], set(primary_bank)
    llr_seconds = scl_seconds = full_message_seconds = cache_seconds = audit_seconds = 0.
    data_bytes = calls = 0
    state_bytes = {}
    for context in contexts:
        tick = time.perf_counter()
        pattern, raw = context['pattern'], context['raw']
        if provider is not None:
            state = context['raw_state_id']
            canonical = context['global_raw_bytes']
            if memoryview(context['global_raw']).cast('B') != canonical:
                raise AssertionError('Global residual bytes and array disagree')
            if state in state_bytes and state_bytes[state] != canonical:
                raise AssertionError('A raw-state index cannot refer to different complete bytes')
            state_bytes[state] = canonical
            provider.extend(context['bank'])
            if provider.ids != set(context['bank']):
                raise AssertionError('Historical bank must be monotone and exact')
            key = (pattern, state, provider.bank_key)
        else:
            key = (pattern, context['gaussian'].tobytes())
        hit = key in cache
        cache_seconds += time.perf_counter()-tick
        if hit:
            ids, llr_hash = cache[key]
            query_scl_seconds = query_llr_seconds = 0.
        else:
            tick = time.perf_counter()
            if provider is None:
                llr = 2 * scenario.model.amplitudes[pattern] * raw / (scenario.noise_var + 1/scenario.model.n)
            else:
                llr = provider.llr(pattern, context['global_raw'])
            query_llr_seconds = time.perf_counter()-tick
            llr_seconds += query_llr_seconds
            tick = time.perf_counter()
            payloads, _ = code.decode_list(llr)
            query_scl_seconds = time.perf_counter()-tick
            scl_seconds += query_scl_seconds
            calls += 1
            tick = time.perf_counter()
            ids = [scenario.model.word(pattern, payload) for payload in payloads]
            full_message_seconds += time.perf_counter()-tick
            tick = time.perf_counter()
            llr_hash = hashlib.sha256(llr.tobytes()).hexdigest()
            cache[key] = (ids, llr_hash)
            data_bytes += sum(len(value) for value in key if isinstance(value, bytes))
            data_bytes += sum((word.bit_length()+7)//8 for word in ids)
            audit_seconds += time.perf_counter()-tick
        if mode == 'gaussian128' and ids != context['old_ids']:
            raise AssertionError('Ordinary128 fails to reproduce the saved complete payload list')
        tick = time.perf_counter()
        fresh = sorted(set(ids)-found)
        found.update(ids)
        full_message_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        bank_encoded = json.dumps(context['bank'], separators=(',', ':')).encode()
        rows.append(dict(query=context['query'], pattern=pattern, pre_action_sha256=context['action_sha256'],
            raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), bank_sha256=hashlib.sha256(bank_encoded).hexdigest(),
            global_raw_sha256=context['global_raw_sha256'], raw_state_id=context['raw_state_id'],
            historical_bank_size=len(context['bank']), llr_sha256=llr_hash, ids=ids, new_ids=fresh, cache_hit=hit,
            scl_seconds=query_scl_seconds, llr_seconds=query_llr_seconds))
        audit_seconds += time.perf_counter()-tick
    tick = time.perf_counter()
    final_bank = CountBank(scenario, found)
    bank_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    fitted, fit = final_bank.refit(terminal, max_moves=2000)
    fit_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    action, completion = support_completion(scenario, fitted, found)
    completion_seconds = time.perf_counter()-tick
    seconds = time.perf_counter()-started
    provider_meta = provider.stats() if provider is not None else None
    setup = provider_meta['setup_seconds'] if provider_meta else 0.
    # Provider bank updates are inside cache_seconds; mixture arithmetic is inside llr_seconds.
    charged = code_seconds+setup+llr_seconds+scl_seconds+full_message_seconds+cache_seconds+audit_seconds
    charged += bank_seconds+fit_seconds+completion_seconds
    meta = dict(complete=fit['converged'], queries=rows, logical_queries=len(contexts), actual_scl_calls=calls,
        cache_hits=len(contexts)-calls, cache_data_bytes=data_bytes, code_seconds=code_seconds,
        referenced_global_raw_states=len(state_bytes), referenced_global_raw_bytes=sum(map(len, state_bytes.values())),
        provider=provider_meta, llr_seconds=llr_seconds, scl_seconds=scl_seconds, full_message_seconds=full_message_seconds,
        cache_seconds=cache_seconds, audit_seconds=audit_seconds, final_bank_construction_seconds=bank_seconds,
        refit_seconds=fit_seconds, refit=fit, cancellation_action=sorted(fitted.items()), completion=completion,
        completion_seconds=completion_seconds, other_seconds=seconds-charged, seconds=seconds,
        final_bank_sparse_bytes=final_bank.matrix.data.nbytes+final_bank.matrix.indices.nbytes+final_bank.matrix.indptr.nbytes)
    return action, found, meta


def metrics(action, bank, labels, k):
    truth = Counter(labels)
    matches = (truth & action).total()
    return dict(misses=k-matches, false_copies=action.total()-matches, output_copies=action.total(),
                bank_misses=sum(count for word, count in truth.items() if word not in bank))


def summarize(rows):
    names = ('baseline', *MODES)
    totals = {name:{metric:sum(row[name]['metrics'][metric] for row in rows)
                    for metric in ('misses', 'false_copies', 'output_copies', 'bank_misses')} for name in names}
    exclusive = set().union(*(set(row['exclusive_retained']) for row in rows))
    frames = sorted({row['seed'] for row in rows if row['exclusive_retained']})
    gates = dict(exclusive_discovery=len(exclusive) >= 2 and len(frames) >= 2,
        completed_miss_improvement=totals['exterior128']['misses'] <= totals['baseline']['misses']-2
            and totals['exterior128']['misses'] <= totals['gaussian512']['misses']-2,
        complete=all(row[mode]['meta']['complete'] for row in rows for mode in MODES),
        count_caps=all(row[name]['metrics']['output_copies'] <= 100 for row in rows for name in names))
    return dict(frames=len(rows), totals=totals, exclusive_retained=sorted(exclusive), exclusive_frames=frames,
        gates=gates, advance=all(gates.values()), logical_queries=sum(row[MODES[0]]['meta']['logical_queries'] for row in rows),
        actual_scl_calls={mode:sum(row[mode]['meta']['actual_scl_calls'] for row in rows) for mode in MODES},
        supplemental_seconds={mode:sum(row[mode]['wall_seconds']+row['context_reconstruction']['seconds'] for row in rows)
                              for mode in MODES})


def main(out):
    started = time.perf_counter()
    design, preflight = [json.loads((out / name).read_text()) for name in ('design.json', 'preflight.json')]
    hashes = {name:digest(ROOT / name) for name in SOURCES}
    saved_hashes = {str(source_path(seed).relative_to(ROOT)):digest(source_path(seed)) for seed in SEEDS}
    finite_hashes = {name:digest(ROOT / name) for name in FINITE_ARTIFACTS}
    if (preflight.get('passed') is not True or preflight['source_sha256'] != hashes
            or preflight['saved_frame_sha256'] != saved_hashes or preflight['design_sha256'] != digest(out / 'design.json')
            or preflight['finite_artifact_sha256'] != finite_hashes):
        raise ValueError('Passed independent preflight and unchanged sources/design/saved frames are required')
    if design['seeds'] != SEEDS or design['modes'] != list(MODES) or design['logical_h2_contexts'] != 1938:
        raise ValueError('Panel differs from the prospective design')
    eligible = []
    logical = 0
    for seed in SEEDS:
        saved = json.loads(source_path(seed).read_text())
        count = sum(query['outside_count'] == 2 for query in primary_of(saved)['meta']['queries'])
        if count:
            eligible.append(seed)
        logical += count
    if logical != 1938 or len(eligible) != 17 or eligible != design['eligible_seeds']:
        raise AssertionError('Observation-only h=2 eligibility changed')
    for name in SOURCES + FINITE_ARTIFACTS:
        path = out / 'source' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
    write(out / 'source_freeze.json', dict(utc=datetime.now(timezone.utc).isoformat(), source_sha256=hashes,
        saved_frame_sha256=saved_hashes, finite_artifact_sha256=finite_hashes, design_sha256=digest(out / 'design.json'),
        preflight_sha256=digest(out / 'preflight.json'), environment=dict(python=platform.python_version(),
        numpy=importlib.metadata.version('numpy'), scipy=importlib.metadata.version('scipy'), platform=platform.platform())))
    rows = []
    for frame_index, seed in enumerate(eligible):
        saved = json.loads(source_path(seed).read_text())
        tick = time.perf_counter()
        model, _ = geometry(seed)
        scenario, labels = make_frame(model, seed, 0)
        reconstruction_seconds = time.perf_counter()-tick
        for field, data in [('positions_sha256', model.positions), ('amplitudes_sha256', model.amplitudes), ('y_sha256', scenario.y)]:
            if hashlib.sha256(data.tobytes()).hexdigest() != saved[field]:
                raise AssertionError('Saved physical geometry/source/noise differs')
        if labels != saved['labels']:
            raise AssertionError('Saved labels differ')
        contexts, reconstruction = historical_contexts(scenario, saved)
        primary = primary_of(saved)
        terminal = Counter(dict(primary['action']))
        baseline, completion = support_completion(scenario, terminal, primary['bank'])
        row = dict(seed=seed, frame=0, geometry_source_seconds=reconstruction_seconds, context_reconstruction=reconstruction,
            baseline=dict(action=sorted(baseline.items()), completion=completion,
                          metrics=metrics(baseline, primary['bank'], labels, scenario.k)))
        order = MODES[frame_index % 3:] + MODES[:frame_index % 3]
        for mode in order:
            tick = time.perf_counter()
            action, bank, meta = run_arm(scenario, contexts, terminal, primary['bank'], mode)
            wall_seconds = time.perf_counter()-tick
            row[mode] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta, wall_seconds=wall_seconds,
                             metrics=metrics(action, bank, labels, scenario.k))
        retained = set(dict(row['exterior128']['action'])) & set(labels)
        row['new_retained'] = sorted(retained-set(primary['bank']))
        row['exclusive_retained'] = sorted(retained-set(primary['bank'])-set(row['gaussian512']['bank']))
        row['arm_order'] = list(order)
        write(out / f'frame_{seed}.json', row)
        rows.append(row)
        print(json.dumps(dict(seed=seed, contexts=len(contexts), misses={name:row[name]['metrics']['misses']
            for name in ('baseline', *MODES)}, exclusive=len(row['exclusive_retained']),
            elapsed_seconds=time.perf_counter()-started)), flush=True)
    if hashes != {name:digest(ROOT / name) for name in SOURCES}:
        raise AssertionError('Executed sources changed during the run')
    if (preflight['design_sha256'] != digest(out / 'design.json')
            or saved_hashes != {str(source_path(seed).relative_to(ROOT)):digest(source_path(seed)) for seed in SEEDS}
            or finite_hashes != {name:digest(ROOT / name) for name in FINITE_ARTIFACTS}):
        raise AssertionError('Frozen design or saved physical inputs changed during the run')
    result = summarize(rows)
    if result['logical_queries'] != 1938:
        raise AssertionError('Logical query support is incomplete')
    result.update(scope=design['scope'], elapsed_seconds=time.perf_counter()-started,
        geometry_source_seconds=sum(row['geometry_source_seconds'] for row in rows), source_unchanged=True, all_inputs_unchanged=True,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    write(out / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
