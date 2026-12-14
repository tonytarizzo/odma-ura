"""Fresh paired query gate for exact single-projection extrinsic messages and one-pass aggregation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_projection_extrinsic import ProjectionExtrinsicCode
from framework.polar_tractable import bits
from rollback_frames import geometry, make_frame
from diagnose_coordinate_projections import clean, digest
from diagnose_large_b_discovery import summarize


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'source_freeze.json').exists() or (out / 'rows.jsonl').exists():
        raise FileExistsError('Choose a fresh output directory')
    sources = ['baselines/polar.py', 'baselines/odma_polar.py', 'benchmarks/polar_energy_geometry.py',
               'framework/polar_tractable.py', 'framework/polar_projected_code.py',
               'framework/polar_projection_extrinsic.py', 'jobs/037_polar_tractable/rollback_frames.py',
               'jobs/037_polar_tractable/diagnose_coordinate_projections.py',
               'jobs/037_polar_tractable/diagnose_large_b_discovery.py',
               'jobs/037_polar_tractable/diagnose_projection_extrinsic.py', 'tests/polar_projection_extrinsic_test.py']
    for relative in sources:
        target = out / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copyfile(ROOT / 'results/polar_continued_largeB_2026-11-11/extrinsic_design.json', out / 'design.json')
    manifest = dict(design_sha256=digest(out / 'design.json'), source_sha256={p: digest(ROOT / p) for p in sources})
    (out / 'source_freeze.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main(out):
    started = time.perf_counter()
    manifest = freeze(out)
    code = PolarCode(87, 512, 16, 128)
    tick = time.perf_counter()
    method = ProjectionExtrinsicCode(code)
    setup_seconds = time.perf_counter() - tick
    if (method.metadata['directions'] != [128, 256, 384] or method.metadata['list_size'] != 128 or
            [f['rank'] for f in method.metadata['factors']] != [17, 11, 17]):
        raise AssertionError('Provider differs from the prospectively frozen construction')
    codes = {f'scl{size}': PolarCode(87, 512, 16, size) for size in (128, 512, 4096)}
    (out / 'setup.json').write_text(json.dumps(clean(method.metadata), indent=2) + '\n')
    rows, frames = [], []
    with (out / 'rows.jsonl').open('x') as handle:
        for seed in range(5801, 5805):
            tick = time.perf_counter()
            model, balance = geometry(seed)
            geometry_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            scenario, labels = make_frame(model, seed, 0)
            frame_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            noise = scenario.y.copy()
            for word in labels:
                p, signal = model.symbols(word)
                noise[model.positions[p]] -= signal
            isolation_seconds = time.perf_counter() - tick
            frames.append(dict(seed=seed, frame=0, truth=labels, balance=balance, geometry_seconds=geometry_seconds,
                               frame_seconds=frame_seconds, isolation_seconds=isolation_seconds,
                               y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
                               repeated_pattern_copies=sum(c for c in Counter(w >> 87 for w in labels).values() if c > 1)))
            for slot, target in enumerate(labels[:8]):
                pattern, _ = model.split(target)
                for mode in ('mixed', 'isolated'):
                    tick = time.perf_counter()
                    if mode == 'mixed':
                        observation = scenario.y[model.positions[pattern]]
                        variance = scenario.noise_var + 99 / model.n
                    else:
                        _, signal = model.symbols(target)
                        observation = signal + noise[model.positions[pattern]]
                        variance = scenario.noise_var
                    llr = 2 * model.amplitudes[pattern] * observation / variance
                    llr_seconds = time.perf_counter() - tick
                    record = dict(seed=seed, frame=0, slot=slot, target=target, pattern=pattern, mode=mode,
                                  variance=variance, llr_seconds=llr_seconds,
                                  llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest())
                    arms = ['feedback', *codes]
                    offset = (seed + slot + (mode == 'isolated')) % len(arms)
                    for arm in arms[offset:] + arms[:offset]:
                        tick = time.perf_counter()
                        payloads, meta = method.query(llr) if arm == 'feedback' else codes[arm].decode_list(llr)
                        seconds = time.perf_counter() - tick
                        ids = [model.word(pattern, payload) for payload in payloads]
                        record[arm] = dict(ids=ids, hit=target in ids, first_hit=bool(ids and ids[0] == target),
                                           seconds=seconds, meta=meta if arm == 'feedback' else {})
                    tick = time.perf_counter()
                    union_ids = sorted(set(record['feedback']['ids']) | set(record['scl128']['ids']))
                    scores = {w: float((1. - 2. * code.encode(bits(model.split(w)[1], 87))) @ llr / 2) for w in union_ids}
                    union_ids.sort(key=lambda w: (-scores[w], w))
                    union_seconds = time.perf_counter() - tick
                    record['extrinsic'] = dict(ids=union_ids, hit=target in union_ids,
                        first_hit=bool(union_ids and union_ids[0] == target), physical_scores=[scores[w] for w in union_ids],
                        seconds=record['feedback']['seconds'] + record['scl128']['seconds'] + union_seconds,
                        union_seconds=union_seconds)
                    rows.append(clean(record))
                    handle.write(json.dumps(rows[-1]) + '\n')
                    handle.flush()
                    print(json.dumps(dict(seed=seed, slot=slot, mode=mode,
                        hits={arm: record[arm]['hit'] for arm in arms + ['extrinsic']}, elapsed=time.perf_counter()-started)), flush=True)
    result = summarize(rows, 'extrinsic')
    for mode in ('mixed', 'isolated'):
        selected = [r for r in rows if r['mode'] == mode]
        result['totals'][mode]['feedback'] = dict(hits=sum(r['feedback']['hit'] for r in selected),
            first_hits=sum(r['feedback']['first_hit'] for r in selected), seconds=sum(r['feedback']['seconds'] for r in selected),
            candidates=sum(len(r['feedback']['ids']) for r in selected))
    result['capability_gate']['isolated_standalone'] = (
        result['totals']['isolated']['feedback']['hits'] >= .9 * result['totals']['isolated']['scl128']['hits'])
    mixed = [r for r in rows if r['mode'] == 'mixed']
    key = lambda r: (r['seed'], r['frame'], r['target'])
    extra512 = {key(r) for r in mixed if r['feedback']['hit'] and not r['scl128']['hit'] and not r['scl512']['hit']}
    extra4096 = {key(r) for r in mixed if r['feedback']['hit'] and not any(r[a]['hit'] for a in codes)}
    result['feedback_exclusive_vs128_and512'] = len(extra512)
    result['feedback_exclusive_vs_all_controls'] = len(extra4096)
    result['capability_gate']['new_from_feedback_vs128_and512'] = len(extra512) >= 2
    result['capability_passed'] = all(result['capability_gate'].values())
    result['distinctive_vs4096'] = len(extra4096) >= 1
    result['integration_eligible'] = result['capability_passed'] and result['distinctive_vs4096']
    result.update(setup_seconds=setup_seconds, frames=frames, geometry_seconds=sum(f['geometry_seconds'] for f in frames),
                  frame_generation_seconds=sum(f['frame_seconds'] for f in frames),
                  noise_extraction_seconds=sum(f['isolation_seconds'] for f in frames),
                  llr_seconds=sum(r['llr_seconds'] for r in rows),
                  elapsed_seconds=time.perf_counter()-started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  source_hashes_unchanged={p: digest(ROOT / p) == h for p, h in manifest['source_sha256'].items()},
                  source_freeze_sha256=digest(out / 'source_freeze.json'))
    if not all(result['source_hashes_unchanged'].values()):
        raise AssertionError('An executed source changed after the pre-outcome freeze')
    (out / 'summary.json').write_text(json.dumps(clean(result), indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('frames', 'totals')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
