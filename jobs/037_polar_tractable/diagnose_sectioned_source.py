"""Fresh paired conditional replication of the fixed sectioned encoder and CRC-weighted sampler."""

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
from framework.polar_sectioned import Interface, SectionCode
from framework.polar_tractable import PolarModel, bits, integer
from rollback_frames import geometry, make_frame
from diagnose_full_pattern import digest, write_json

BASE = ROOT / 'results/polar_continued_largeB_2026-11-11'
SEEDS, SLOTS, LISTS = list(range(6001, 6005)), list(range(16)), (128, 512, 4096)


def array_hash(values):
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'source_freeze.json').exists() or list(out.glob('frame_*.json')):
        raise FileExistsError('Choose a fresh output directory')
    design = json.loads((BASE / 'section_design.json').read_text())
    checked = json.loads((BASE / 'section_audit/pre_main.json').read_text())
    if not checked['passed']:
        raise ValueError('Independent finite preflight must pass before the channel panel')
    if checked['design_sha256'] != digest(BASE / 'section_design.json'):
        raise ValueError('Independent preflight describes a different declaration')
    if any(digest(ROOT / p) != h for p,h in checked['source_sha256'].items()):
        raise ValueError('Audited sectioned-code sources changed after preflight')
    if design['panel']['seeds'] != SEEDS or design['panel']['slots'] != SLOTS:
        raise ValueError('Driver and prospective panel disagree')
    if design['construction']['precision'] != 128 or design['construction']['samples'] != 128:
        raise ValueError('The archived construction is fixed')
    (out / 'design.json').write_bytes((BASE / 'section_design.json').read_bytes())
    sources = ['baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py',
        'framework/polar_tractable.py', 'framework/polar_sectioned.py', 'tests/polar_sectioned_test.py',
        'jobs/037_polar_tractable/rollback_frames.py', 'jobs/037_polar_tractable/diagnose_full_pattern.py',
        'jobs/037_polar_tractable/diagnose_sectioned_source.py']
    for relative in sources:
        target = out / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / relative).read_bytes())
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), sources={p:digest(ROOT / p) for p in sources},
        design_sha256=digest(out / 'design.json'), pre_main_sha256=digest(BASE / 'section_audit/pre_main.json'))
    write_json(out / 'source_freeze.json', manifest)
    return manifest


def summarize(rows):
    if [(r['seed'], r['slot']) for r in rows] != [(seed, slot) for seed in SEEDS for slot in SLOTS]:
        raise ValueError('Require all64 predetermined conditional targets')
    original_hits = {str(size):sum(r['original'][str(size)]['hit'] for r in rows) for size in LISTS}
    hits = sum(r['changed_hit'] for r in rows)
    expected = sum(r['nominal_expected_inclusion'] for r in rows)
    exclusive = [r for r in rows if r['changed_hit'] and not any(a['hit'] for a in r['original'].values())]
    gates = dict(observed_two_more_than4096=hits >= original_hits['4096'] + 2,
        nominal_expected_two_more_than4096=expected >= original_hits['4096'] + 2,
        four_exclusive_targets=len(exclusive) >= 4, exclusive_on_two_frames=len({r['seed'] for r in exclusive}) >= 2,
        all64_complete=len(rows) == 64)
    return dict(original_hits=original_hits, changed_hits=hits, nominal_expected_inclusion=expected,
        changed_local_diagnostic_hits=sum(r['changed_local_hit'] for r in rows), gates=gates, passed=all(gates.values()),
        exclusive_targets=[dict(seed=r['seed'], slot=r['slot'], target=r['target']) for r in exclusive],
        original_query_seconds={str(size):sum(r['original'][str(size)]['seconds'] for r in rows) for size in LISTS},
        changed_query_seconds=sum(r['query_wall_seconds'] for r in rows),
        changed_sample_seconds=sum(r['sample_wall_seconds'] for r in rows),
        changed_reconstruction_seconds=sum(r['changed_reconstruction_seconds'] for r in rows),
        llr_seconds=sum(r['llr_seconds'] for r in rows), observer_seconds=sum(r['observer_seconds'] for r in rows),
        original_llr_seconds=sum(r['original_llr_seconds'] for r in rows),
        changed_llr_seconds=sum(r['changed_llr_seconds'] for r in rows),
        maximum_factor_rounding_relative_bound=max(r['quantization_relative_error'] for r in rows),
        decision='observation_driven_changed_receiver_eligible' if all(gates.values()) else 'fixed_changed_source_gate_failed',
        scope='64 supplied-pattern targets in four paired fresh frames; changed encoder, no receiver or count-PUPE result')


def physical_scores(model, observation, pattern, ids, variance):
    """Single-waveform versus noise log likelihood ratios; not multiuser posterior scores."""
    if not ids:
        return []
    payloads = np.asarray([bits(model.split(word)[1], model.b) for word in ids])
    signs = 1 - 2 * model.code.encode(payloads).astype(float)
    correlations = signs @ (model.amplitudes[pattern] * observation[model.positions[pattern]])
    return ((correlations - .5) / variance).tolist()


def main(out):
    started = time.perf_counter()
    manifest = freeze(out)
    tick = time.perf_counter()
    section_code = SectionCode()
    interface = Interface(section_code)
    section_setup_seconds = time.perf_counter() - tick
    controls, original_code_setup_seconds = {}, {}
    for size in LISTS:
        tick = time.perf_counter()
        controls[size] = PolarCode(87, 512, 16, size)
        original_code_setup_seconds[str(size)] = time.perf_counter() - tick
    rows, frames = [], []
    for seed in SEEDS:
        tick = time.perf_counter()
        original, balance = geometry(seed)
        geometry_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        changed = PolarModel(section_code, original.positions, original.amplitudes, original.n)
        changed_model_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        scenario, labels = make_frame(original, seed, 0)
        rng = np.random.default_rng([671129, seed, 0])
        messages = rng.integers(2, size=(100, 100), dtype=np.uint8)
        if labels != [integer(v) for v in messages]:
            raise AssertionError('Paired source regeneration differs')
        noise = rng.normal(0, np.sqrt(scenario.noise_var), original.n)
        changed_y = noise.copy()
        for word in labels:
            pattern, values = changed.symbols(word)
            changed_y[changed.positions[pattern]] += values
        source_seconds = time.perf_counter() - tick
        pattern_counts = Counter(word >> 87 for word in labels)
        frame_rows = []
        for slot in SLOTS:
            target = labels[slot]
            pattern, payload = original.split(target)
            variance = scenario.noise_var + 99 / original.n
            tick = time.perf_counter()
            old_llr = 2 * original.amplitudes[pattern] * (
                scenario.y[original.positions[pattern]] - 99 * original.mean[original.positions[pattern]]) / variance
            original_llr_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            new_llr = 2 * changed.amplitudes[pattern] * (
                changed_y[changed.positions[pattern]] - 99 * changed.mean[changed.positions[pattern]]) / variance
            changed_llr_seconds = time.perf_counter() - tick
            llr_seconds = original_llr_seconds + changed_llr_seconds
            ordinary = {}
            for size in LISTS:
                tick = time.perf_counter()
                payloads, _ = controls[size].decode_list(old_llr)
                ids = [original.word(pattern, v) for v in payloads]
                ordinary[str(size)] = dict(ids=ids, seconds=time.perf_counter() - tick)
            tick = time.perf_counter()
            query = interface.query(new_llr)
            query_seconds = time.perf_counter() - tick
            sample_seed = 910000 + 100 * seed + slot
            tick = time.perf_counter()
            draws, internal_sample_seconds = interface.sample(query, 128, sample_seed)
            sample_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            sampled_ids = [changed.word(pattern, v) for v in draws]
            reconstruction_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            maxima = np.concatenate([t['inputs'][np.argmax(t['signs'] @ new_llr[j*64:(j+1)*64] / 2)]
                                     for j, t in enumerate(interface.tables)])
            local_id = changed.word(pattern, maxima[:87])
            exact_probability = interface.target_probability(bits(payload, 87), query)
            probability = float(exact_probability)
            expected = 1. if probability == 1. else float(-np.expm1(128 * np.log1p(-probability)))
            for arm in ordinary.values():
                arm['hit'] = target in arm['ids']
                arm['raw_single_waveform_scores'] = physical_scores(
                    original, scenario.y, pattern, arm['ids'], scenario.noise_var)
            target_score = float((1 - 2 * section_code.encode(bits(payload, 87)).astype(float)) @ new_llr / 2)
            row = dict(seed=seed, frame=0, slot=slot, pattern=pattern, target=target,
                pattern_multiplicity=pattern_counts[pattern], sample_seed=sample_seed, original=ordinary,
                sampled_ids=sampled_ids, changed_hit=target in sampled_ids,
                changed_local_id=local_id, changed_local_hit=target == local_id,
                nominal_rounded_probability=probability, nominal_expected_inclusion=expected,
                rounded_probability_numerator=str(exact_probability.numerator),
                rounded_probability_denominator=str(exact_probability.denominator),
                changed_surrogate_target_score=target_score,
                changed_raw_single_waveform_target_score=physical_scores(
                    changed, changed_y, pattern, [target], scenario.noise_var)[0],
                changed_raw_single_waveform_sample_scores=physical_scores(
                    changed, changed_y, pattern, sampled_ids, scenario.noise_var),
                original_raw_single_waveform_target_score=physical_scores(
                    original, scenario.y, pattern, [target], scenario.noise_var)[0],
                rounded_partition_integer=str(int(query['suffix'][0][0])),
                shifts=query['shifts'], logz=query['logz'], quantization_relative_error=query['quantization_relative_error'],
                maximum_integer_bits=query['maximum_integer_bits'], llr_seconds=llr_seconds,
                original_llr_seconds=original_llr_seconds, changed_llr_seconds=changed_llr_seconds,
                old_llr_sha256=array_hash(old_llr), changed_llr_sha256=array_hash(new_llr),
                query_wall_seconds=query_seconds, sample_wall_seconds=sample_seconds,
                query_internal_seconds=query['seconds'], sample_internal_seconds=internal_sample_seconds,
                changed_reconstruction_seconds=reconstruction_seconds, observer_seconds=time.perf_counter() - tick)
            frame_rows.append(row)
            rows.append(row)
            print(json.dumps(dict(seed=seed, slot=slot, changed_hit=row['changed_hit'],
                original_hits={s:a['hit'] for s,a in ordinary.items()}, query_seconds=query_seconds,
                sample_seconds=sample_seconds)), flush=True)
        frame = dict(seed=seed, frame=0, labels=labels, balance=balance, rows=frame_rows,
            positions_sha256=array_hash(original.positions), amplitudes_sha256=array_hash(original.amplitudes),
            original_y_sha256=array_hash(scenario.y), changed_y_sha256=array_hash(changed_y), noise_sha256=array_hash(noise),
            original_mean_sha256=array_hash(original.mean), changed_mean_sha256=array_hash(changed.mean),
            original_constant_outputs=original.keys.count(0), changed_constant_outputs=changed.keys.count(0),
            geometry_seconds=geometry_seconds, changed_model_seconds=changed_model_seconds, source_seconds=source_seconds)
        write_json(out / f'frame_{seed}.json', frame)
        frames.append(frame)
    result = summarize(rows)
    unchanged = {p:digest(ROOT / p) == h for p,h in manifest['sources'].items()}
    if not all(unchanged.values()):
        raise AssertionError('Executed sources changed after freeze')
    result.update(section_setup_seconds=section_setup_seconds, original_code_setup_seconds=original_code_setup_seconds,
        geometry_seconds=sum(f['geometry_seconds'] for f in frames), changed_model_seconds=sum(f['changed_model_seconds'] for f in frames),
        source_seconds=sum(f['source_seconds'] for f in frames), source_hashes_unchanged=unchanged,
        elapsed_seconds=time.perf_counter() - started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    result['original_conditional_with_geometry_seconds'] = {
        s:result['geometry_seconds'] + original_code_setup_seconds[s] + result['original_llr_seconds'] + seconds
        for s,seconds in result['original_query_seconds'].items()}
    result['changed_conditional_with_geometry_seconds'] = (
        result['geometry_seconds'] + result['changed_model_seconds'] + section_setup_seconds + result['changed_llr_seconds']
        + result['changed_query_seconds'] + result['changed_sample_seconds'] + result['changed_reconstruction_seconds'])
    write_json(out / 'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
