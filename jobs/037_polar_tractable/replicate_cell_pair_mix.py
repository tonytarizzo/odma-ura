"""Prospective four-frame frozen-cut replication of single/joint polar candidate recombination."""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from diagnose_cell_beam import run
from diagnose_cell_likelihood import panel as likelihood_panel
from diagnose_cell_pair_mix import panel as mix_panel
from rollback_frames import geometry, make_frame


def replicate(out):
    out.mkdir(parents=True, exist_ok=False)
    cases = [(4502, 0), (4502, 1), (4503, 0), (4503, 1)]
    files = [Path(__file__), *(Path(__file__).with_name(name) for name in
             ('diagnose_cell_beam.py', 'diagnose_cell_likelihood.py', 'diagnose_cell_pair_mix.py', 'rollback_frames.py'))]
    design = dict(cases=cases, B=100, K=100, EbN0=.5, width=32, cap=256, priority='density', pattern_split='isolate',
                  single_width=128, joint_widths=[128, 512], seeds=2, no_bp=True,
                  gate='Every first-loss cut is reported; only payload cuts admit these local code queries. No complete PUPE claim.',
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n'); (out / 'sources').mkdir()
    for file in files:
        shutil.copy2(file, out / 'sources' / file.name)
    source = out / 'source'; source.mkdir(); bank = {}
    with (source / 'frames.jsonl').open('x') as handle:
        for seed, frame in cases:
            if seed not in bank:
                bank[seed] = geometry(seed)[0]
            model = bank[seed]; scenario, truth = make_frame(model, seed, frame)
            audit, observer_seconds = [], [0.]

            def observe(step, cells, states, trace):
                if audit and not audit[-1]['compatible_states']:
                    return
                tick = time.perf_counter(); occupied = Counter(); outside = 0
                for word in truth:
                    found = [i for i, c in cells.items() if c.contains(model, word)]
                    if len(found) > 1:
                        raise AssertionError('Cell partition overlap')
                    if found:
                        occupied[found[0]] += 1
                    else:
                        outside += 1
                compatible = sum(not outside and state.counts == occupied for state in states)
                audit.append(dict(step=step, compatible_states=compatible, outside_copies=outside,
                                  split_kind=trace.get('split_kind', 'initial')))
                observer_seconds[0] += time.perf_counter() - tick

            _, meta = run(scenario, width=32, max_refinements=256, pattern_split='isolate', priority='density', observer=observe)
            loss = next((r for r in audit if not r['compatible_states']), None)
            row = dict(seed=seed, snr=.5, frame=frame, split='isolate', oracle=False, first_truth_loss=loss,
                       y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
                       geometry_sha256=hashlib.sha256(model.positions.tobytes() + model.amplitudes.tobytes()).hexdigest(),
                       observer_seconds=observer_seconds[0], audit=audit, **meta)
            handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush()
            print('source', seed, frame, loss, flush=True)
    (source / 'complete.json').write_text(json.dumps(dict(status='finished', records=len(cases))) + '\n')
    # The existing panel requires a first-loss record; retain any censored cases in source and report them separately.
    rows = list(map(json.loads, (source / 'frames.jsonl').read_text().splitlines()))
    eligible = [r for r in rows if r['first_truth_loss'] and r['first_truth_loss']['split_kind'] == 'payload']
    query_source = out / 'query_source'; query_source.mkdir()
    (query_source / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in eligible))
    likelihood_panel(query_source, out / 'single', large=True, widths=(128,), order=1)
    likelihood_panel(query_source, out / 'joint', large=True, widths=(128, 512), order=2)
    adapted = out / 'joint_pools'; adapted.mkdir()
    with (adapted / 'cuts.jsonl').open('w') as handle:
        for cut in map(json.loads, (out / 'joint/cuts.jsonl').read_text().splitlines()):
            wide = {(q['child'], tuple(q['cells'])): q for q in cut['arms']['512']['queries']}
            transformed = dict(seed=cut['seed'], snr=cut['snr'], frame=cut['frame'], true_index=cut['true_index'],
                               y_sha256=cut['y_sha256'], queries=[])
            for q in cut['arms']['128']['queries']:
                row = dict(child=q['child'], cells=q['cells'])
                if len(q['cells']) == 2:
                    base = set(map(tuple, q['pairs'])); extra = set(map(tuple, wide[(q['child'], tuple(q['cells']))]['pairs']))
                    row['pools'] = dict(baseline=dict(pairs=sorted(base)), wide_union=dict(pairs=sorted(base | extra)))
                transformed['queries'].append(row)
            handle.write(json.dumps(transformed) + '\n')
    (adapted / 'provenance.json').write_text(json.dumps(dict(scope='Lossless list adapter, no BP, likelihoods rescored by mix panel',
         source='joint/cuts.jsonl', sha256=hashlib.sha256((out / 'joint/cuts.jsonl').read_bytes()).hexdigest()), indent=2) + '\n')
    mix_panel(query_source, adapted, out / 'single', out / 'mixed', large=True, seeds=2, single_width=128)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', frames=len(cases), payload_cuts=len(eligible),
         ineligible=[dict(seed=r['seed'], frame=r['frame'], first_loss=r['first_truth_loss']) for r in rows if r not in eligible])) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    replicate(parser.parse_args().out)
