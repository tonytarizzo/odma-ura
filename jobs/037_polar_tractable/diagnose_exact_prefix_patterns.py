"""Exact-prefix group calibration and pattern-queue ceiling with one or two correctly uncancelled B100 users."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ROOT/'results/polar_dec35_exploration_2026-11-11/algebra/minimum_groups'
OUT = GROUPS/'exact_prefix'
OLD = GROUPS.parents[1]/'repetition/stage_extension/receiver/main'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GROUPS/'information'))
import model as group_model
import exact_prefix_patterns as exact
from baselines.polar import PolarCode
from benchmarks.polar_energy_geometry import balanced_energy
from framework.polar_tractable import integer
from rollback_frames import geometry

SEEDS, HVALUES = (7001, 7002, 7003, 7004), (1, 2)
NOISE = 1/(200*10**.05)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def source_bindings():
    previous = read(GROUPS/'information/attempt02/source_freeze.json')
    paths = [ROOT/name for name in previous['source_sha256']]
    paths += [Path(__file__).resolve(), Path(exact.__file__), OUT/'design.json', GROUPS/'h1_exact_prefix_advisory.json',
              GROUPS/'h2_exact_prefix_advisory.json', GROUPS/'information/attempt02/finite_results.json',
              GROUPS/'information/finite_design.json', GROUPS/'information/stored_review.json', GROUPS/'design.json']
    paths.extend(OLD/f'frame_{seed}.json' for seed in SEEDS)
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def freeze(run_dir):
    run_dir.mkdir()
    bindings = source_bindings()
    for name in bindings:
        if Path(name).suffix == '.py' or ROOT/name == OUT/'design.json':
            target = run_dir/'source'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT/name).read_bytes())
    write(run_dir/'source_freeze.json', dict(sha256=bindings, python=sys.version, numpy=np.__version__, platform=platform.platform()))


def unchanged(run_dir):
    saved = read(run_dir/'source_freeze.json')['sha256']
    if saved != source_bindings():
        raise RuntimeError('A frozen source or input has changed')
    for name, sha in saved.items():
        if Path(name).suffix == '.py' or ROOT/name == OUT/'design.json':
            assert digest(run_dir/'source'/name) == sha


def peak_bytes():
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maximum if sys.platform == 'darwin' else 1024*maximum)


def close(value, wanted, errors, label, h=None):
    value, wanted = np.asarray(value, float), np.asarray(wanted, float)
    assert value.shape == wanted.shape
    error = float(np.max(abs(value-wanted)))
    assert math.isfinite(error) and error <= 5e-11*(1+(np.max(abs(wanted)) if h is None else h)), (label, error)
    errors[label] = max(errors[label], error)


def group_prior(s, h):
    logpi = np.log(s['pi'])
    if h == 1:
        return logpi
    a, b = np.triu_indices(len(logpi))
    return logpi[a]+logpi[b]+(a != b)*math.log(2.)


def proper(exact_log, surrogate_log, prior):
    weights = np.exp(exact_log)
    return dict(kl=float(weights@(exact_log-surrogate_log)), information=float(weights@(exact_log-prior)),
                score=float(weights@(surrogate_log-prior)))


def tiny_cases():
    errors = Counter()
    # Fields are independent scalar tilt parameters in this algebra check; pilot tilts assign unit mass to +.
    for f1, f2, pilot1, pilot2, x in itertools.product((-1000., 0., 1000.), (-1000., 0., 1000.),
                                                       (False, True), (False, True), (.01, 2.75)):
        sa = np.array([1.] if pilot1 else [-1., 1.])
        sb = np.array([1.] if pilot2 else [-1., 1.])
        loga, logb = f1*sa, f2*sb
        oracle = logsumexp(loga[:, None]+logb[None, :]-x*sa[:, None]*sb[None, :])-logsumexp(loga)-logsumexp(logb)
        delta = exact.overlap_delta(*exact.sign_logs(f1, pilot1), *exact.sign_logs(f2, pilot2), x)
        close(delta, oracle, errors, 'tilted_overlap')
        assert abs(delta) <= x+1e-12
    design = read(GROUPS/'design.json')['finite']
    pos, code = np.array(design['positions']), PolarCode(7, 16, 8)
    gen = code.encode(np.eye(7, dtype=np.uint8)).T
    try:
        group_model.prefix_ranks(gen, 16)
    except ValueError:
        pass
    else:
        raise AssertionError('Dependent full tiny projection was accepted')
    coded = code.encode(np.array(list(itertools.product((0, 1), repeat=7)), dtype=np.uint8))
    cases = 0
    for mode in ('equal', 'balanced'):
        amp = np.full(pos.shape, .25) if mode == 'equal' else np.sqrt(balanced_energy(pos, 24, **design['balancing'])[0])
        s = group_model.prepare(pos, amp, gen, 24)
        g = exact.prepare(s)
        words = np.zeros((4, 128, 24))
        for p in range(4):
            words[p][:, pos[p]] = amp[p]*(1.-2.*coded)
        words = words[:, :, :s['length']]
        axis = np.arange(s['length'])
        ys = (np.zeros(len(axis)), .25*(np.cos((axis+1)/7)+np.sin((axis+3)/11)), np.array([1.5, -1., .7, -.2, 1.1, -1.3]))
        mapping = np.searchsorted(s['locations'], pos[:, 0])
        for y, noise, h in itertools.product(ys, (.0625, .25), HVALUES):
            cases += 1
            pure = -.5*(len(y)*math.log(2*math.pi*noise)+y@y/noise)
            absolute = np.empty((4,)*h)
            for tup in itertools.product(range(4), repeat=h):
                w = words[tup[0]] if h == 1 else words[tup[0]][:, None, :]+words[tup[1]][None, :, :]
                ll = -.5*(len(y)*math.log(2*math.pi*noise)+np.sum((y-w)**2, axis=-1)/noise)
                absolute[tup] = logsumexp(ll)-h*math.log(128)
            z = logsumexp(absolute)
            ex = exact.calculate(g, y, noise, h, 1)
            ex3 = exact.calculate(g, y, noise, h, 3)
            close(ex['log_evidence'], z-h*math.log(4), errors, 'absolute_evidence')
            pattern = (absolute if h == 1 else logsumexp(absolute, axis=1))-z
            close(ex['pattern_log'], pattern, errors, 'pattern_log')
            close(ex['pattern_log'], ex3['pattern_log'], errors, 'row_block_pattern')
            close(ex['cell_log'], ex3['cell_log'], errors, 'row_block_group')
            if h == 2:
                close(ex['duplicate_pattern_probability'], np.exp(logsumexp(absolute.diagonal())-z), errors, 'duplicate_pattern', h)
                field = g['amp']*y[g['resource']]/noise
                single = np.array([logsumexp(-.5*np.sum((y-word)**2, axis=1)/noise)-math.log(128)
                                   -.5*len(y)*math.log(2*math.pi*noise)-pure for word in words])[g['order']]
                blocks = list(exact.pair_blocks(g, single, *exact.sign_logs(field, g['pilot']), noise, 3))
                close(np.concatenate([block for _, block in blocks]), absolute[g['order'][:, None], g['order']]-pure,
                      errors, 'all_ordered_conditional_BFs')
            group_indices = list(itertools.combinations_with_replacement(range(len(s['pi'])), h))
            raw = {groups: [] for groups in group_indices}
            for tup in itertools.product(range(4), repeat=h):
                raw[tuple(sorted(mapping[list(tup)]))].append(absolute[tup]-z)
            oracle_logs = np.array([logsumexp(raw[groups]) for groups in group_indices])
            close(ex['cell_log'], oracle_logs, errors, 'actual_joint_group')
            for subset in itertools.combinations(range(4), 2):
                mass = sum(np.exp(absolute[tup]-z)*sum(p in subset for p in tup) for tup in itertools.product(range(4), repeat=h))
                close(h*np.exp(ex['pattern_log'][list(subset)]).sum(), mass, errors, 'queue_multiplicity', h)
            for approximate in ('U', 'G', 'C'):
                result = group_model.calculate(s, y, h, noise, approximate)
                joints = exact.group_joint(result)
                direct = [group_model.joint_log_probability(result, np.bincount(group, minlength=len(s['pi'])))
                          for group in group_indices]
                close(joints, direct, errors, 'surrogate_compositions')
                metrics = proper(ex['cell_log'], joints, group_prior(s, h))
                close(metrics['score'], metrics['information']-metrics['kl'], errors, 'proper_joint_score')
    return dict(cases=cases, scalar_tilt_cases=72, ordered_word_pairs_per_h2_case=512**2,
                h2_cases=cases//2, rank_rejection=True, maximum_absolute_errors=dict(errors))


def target_geometry(seed):
    tick = time.perf_counter()
    model, _ = geometry(seed)
    geometry_seconds = time.perf_counter()-tick
    saved = read(OLD/f'frame_{seed}.json')['input_snapshot']['arrays']
    for key, value in (('positions', model.positions), ('amplitudes', model.amplitudes), ('mean', model.mean),
                       ('information', model.code.information), ('frozen', model.code.frozen)):
        assert array_hash(value) == saved[key]
    tick = time.perf_counter()
    s = group_model.prepare(model.positions, model.amplitudes, model.code.encode(np.eye(model.b, dtype=np.uint8)).T, model.n)
    g = exact.prepare(s)
    return model, s, g, dict(seed=seed, length=s['length'], groups=len(s['pi']), maximum_rank=int(s['included'].max()-1),
        geometry_seconds=geometry_seconds, index_seconds=time.perf_counter()-tick, exact_index_bytes=sum(
            v.nbytes for v in g.values() if isinstance(v, np.ndarray)), group_owned_bytes=s['owned_array_bytes'],
        incidence_terms=int(g['degree'].sum()), ordered_overlap_terms=int(g['degree']@g['degree']))


def finite(run_dir):
    unchanged(run_dir)
    started = time.perf_counter()
    checks = tiny_cases()
    write(run_dir/'tiny.json', checks)
    _, s, g, work = target_geometry(7001)
    rows = []
    for h in HVALUES:
        result = exact.calculate(g, np.zeros(s['length']), NOISE, h)
        assert abs(float(logsumexp(result['pattern_log']))) < 5e-11
        assert abs(float(logsumexp(result['cell_log']))) < 5e-11
        rows.append({key: value for key, value in result.items() if not isinstance(value, np.ndarray)})
    peak = peak_bytes()
    passed = bool(rows[1]['seconds'] <= 30 and peak <= int(1.5*2**30))
    unchanged(run_dir)
    write(run_dir/'finite.json', dict(passed=passed, rows=rows, geometry=work, peak_bytes=peak, tiny_sha256=digest(run_dir/'tiny.json'),
          elapsed_seconds=time.perf_counter()-started, source_freeze_sha256=digest(run_dir/'source_freeze.json'),
          scope='Deterministic finite and zero-input feasibility; timings are diagnostic.'))
    print(json.dumps(dict(finite_pass=passed, h2_seconds=rows[1]['seconds'], peak_bytes=peak)), flush=True)


def queue(scores):
    return np.argsort(-scores, kind='stable')[:105]


def noisy_draw(model, s, g, seed, h, draw):
    started = time.perf_counter()
    rng = np.random.default_rng([117031, seed, h, draw])
    words = [integer(bits) for bits in rng.integers(2, size=(h, 100), dtype=np.uint8)]
    y = rng.normal(0., math.sqrt(NOISE), model.n)
    labels = []
    for word in words:
        p, signal = model.symbols(word)
        labels.append(p)
        y[model.positions[p]] += signal
    observation = y[:s['length']]
    simulation = time.perf_counter()-started
    result = exact.calculate(g, observation, NOISE, h)
    probs = np.exp(result['pattern_log'])
    controls, costs = {}, dict(exact_seconds=result['seconds'])
    group = np.searchsorted(s['locations'], model.positions[:, 0])
    rankings = dict(prior=np.arange(105), prefix=queue(result['pattern_log']))
    prior = group_prior(s, h)
    for mode in ('U', 'G', 'C'):
        tick = time.perf_counter()
        surrogate = group_model.calculate(s, observation, h, NOISE, mode)
        joint = exact.group_joint(surrogate)
        metrics = proper(result['cell_log'], joint, prior)
        assert math.isclose(metrics['score'], metrics['information']-metrics['kl'], abs_tol=5e-11, rel_tol=5e-11)
        if mode == 'U':
            mean = surrogate['marginals']@np.arange(h+1)
            rankings['U'] = queue((mean/(s['sizes']*h))[group])
        controls[mode] = metrics
        costs[mode+'_seconds'] = time.perf_counter()-tick
    tick = time.perf_counter()
    rankings['magnitude'] = queue(np.abs(y[model.positions]).sum(1))
    costs['magnitude_seconds'] = time.perf_counter()-tick
    tick = time.perf_counter()
    variance = NOISE+(h-1)/model.n
    fields = y[model.positions]*model.amplitudes/variance
    score = fields[:, 0]+(np.logaddexp(fields[:, 1:], -fields[:, 1:])-math.log(2.)).sum(1)
    score -= .5*np.sum(model.amplitudes**2, axis=1)/variance
    rankings['independent_full'] = queue(score)
    costs['independent_full_seconds'] = time.perf_counter()-tick
    costs.update(simulation_seconds=simulation, total_seconds=time.perf_counter()-started)
    observed = {key: sum(p in selected for p in labels) for key, selected in rankings.items()}
    coverage = {key: float(probs[rankings[key]].sum()) for key in ('prior', 'prefix', 'U')}
    assert coverage['prefix']+5e-11 >= max(coverage.values())
    selected_prefix, selected_raw = set(rankings['prefix']), set(rankings['magnitude'])
    return dict(seed=seed, h=h, draw=draw, words=[str(word) for word in words], labels=labels, y_sha256=array_hash(y),
        exact_evidence=result['log_evidence'], exact_pattern_log_sha256=array_hash(result['pattern_log']),
        exact_cell_log_sha256=array_hash(result['cell_log']), duplicate_posterior=result['duplicate_pattern_probability'],
        group=controls, costs=costs, queues={name: indices.tolist() for name, indices in rankings.items()}, observed=observed,
        prefix_only_multiplicity=sum(p in selected_prefix-selected_raw for p in labels),
        magnitude_only_multiplicity=sum(p in selected_raw-selected_prefix for p in labels), conditional_coverage_fraction=coverage)


def summarize(rows, banks):
    assert [(r['seed'], r['h'], r['draw']) for r in rows] == list(itertools.product(SEEDS, HVALUES, range(16)))
    strata = []
    for seed, h in itertools.product(SEEDS, HVALUES):
        chosen = [row for row in rows if row['seed'] == seed and row['h'] == h]
        groups = {mode: {key: float(np.mean([r['group'][mode][key] for r in chosen]))
                        for key in ('score', 'kl', 'information')} for mode in ('U', 'G', 'C')}
        kl_u = groups['U']['kl']
        good = {mode: kl_u-groups[mode]['kl'] >= max(.01, .1*kl_u) for mode in ('G', 'C')}
        good['C_vs_G'] = groups['G']['kl']-groups['C']['kl'] >= .005
        coverage = {key: float(np.mean([r['conditional_coverage_fraction'][key] for r in chosen]))
                    for key in ('prior', 'prefix', 'U')}
        strata.append(dict(seed=seed, h=h, samples=len(chosen), mean_group=groups, group_gates=good,
            conditional_coverage_fraction=coverage, prefix_minimum_coverage_gate=coverage['prefix'] >= .5,
            actual_included={name: sum(r['observed'][name] for r in chosen) for name in chosen[0]['observed']}))
    totals = []
    for h in HVALUES:
        chosen = [r for r in rows if r['h'] == h]
        included = {key: sum(r['observed'][key] for r in chosen) for key in chosen[0]['observed']}
        totals.append(dict(h=h, draws=len(chosen), transmitted=h*len(chosen), actual_included=included,
            empirical_queue_gate=included['prefix'] >= included['magnitude']-.05*h*len(chosen),
            exclusive_prefix=sum(r['prefix_only_multiplicity'] for r in chosen),
            exclusive_magnitude=sum(r['magnitude_only_multiplicity'] for r in chosen)))
    return dict(draws=len(rows), geometry=banks, strata=strata, totals_by_h=totals,
        gates=dict(G=all(s['group_gates']['G'] for s in strata),
            C=all(s['group_gates']['C'] and s['group_gates']['C_vs_G'] for s in strata),
            standalone_queue=all(s['prefix_minimum_coverage_gate'] for s in strata) and all(t['empirical_queue_gate'] for t in totals)),
        repeated_pattern_copies=sum(r['h']-len(set(r['labels'])) for r in rows),
        repeated_message_copies=sum(r['h']-len(set(r['words'])) for r in rows),
        seconds={name:sum(r['costs'][name] for r in rows) for name in rows[0]['costs']}, peak_bytes=peak_bytes(),
        scope='Correctly cancelled original-source h1/2 diagnostic on four reused geometries with new independent source/noise. '
              'Exact posterior and queue ceiling apply only to the common signed prefix. No SCL or complete-receiver output.')


def noisy(run_dir):
    unchanged(run_dir)
    previous = read(run_dir/'finite.json')
    assert previous['passed'] and previous['source_freeze_sha256'] == digest(run_dir/'source_freeze.json')
    assert previous['tiny_sha256'] == digest(run_dir/'tiny.json')
    rows, banks = [], []
    started = time.perf_counter()
    for seed in SEEDS:
        model, s, g, bank = target_geometry(seed)
        banks.append(bank)
        for h in HVALUES:
            for i in range(16):
                row = noisy_draw(model, s, g, seed, h, i)
                write(run_dir/f'draw_{seed}_{h}_{i:02}.json', row)
                rows.append(row)
            print(json.dumps(dict(seed=seed, h=h, draws=16, elapsed_seconds=time.perf_counter()-started)), flush=True)
    unchanged(run_dir)
    result = summarize(rows, banks)
    result.update(elapsed_seconds=time.perf_counter()-started, source_freeze_sha256=digest(run_dir/'source_freeze.json'),
                  finite_sha256=digest(run_dir/'finite.json'))
    write(run_dir/'noisy.json', result)
    print(json.dumps(result['gates']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'finite', 'noisy'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    {'freeze': freeze, 'finite': finite, 'noisy': noisy}[args.stage](args.out.resolve())
