"""Verify the complete independent K250 confirmation panel and estimate paired 5% PUPE crossings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study
from paper_curve_analysis import crossing, interval, report_crossing

DRAWS = 5000
METRICS = ('list_misses', 'count_misses', 'false_copies', 'foreign_ids', 'output_copies', 'list_size')
ARMS = study.ARMS


def bounds(case, grid):
    if grid and case[3] is not None:
        return tuple(case[3])
    return case[1], case[2]


def gain_bounds(first, second, grid):
    a, b = bounds(first, grid)
    c, d = bounds(second, grid)
    return a-d, b-c


def paired_interval(pairs):
    lower, upper = zip(*pairs, strict=True)
    return interval(lower, upper)


def finite_bounds(pair):
    return [float(v) if np.isfinite(v) else None for v in pair]


def crossings(losses, grid, weights):
    frames, points, arms = losses.shape
    observed = losses.sum(axis=0)
    boot = (weights @ losses.reshape(frames, -1)).reshape(-1, points, arms)
    point = [crossing(grid, col, 250*frames) for col in observed.T]
    draws = [[crossing(grid, col, 250*frames) for col in rep.T] for rep in boot]
    estimates, gains = {}, {}
    for i, arm in enumerate(ARMS):
        cases = [rep[i] for rep in draws]
        estimates[arm] = dict(**report_crossing(point[i]), bootstrap_status=dict(Counter(c[0] for c in cases)),
                              bootstrap_95_db=paired_interval(bounds(c, False) for c in cases),
                              grid_aware_95_db=paired_interval(bounds(c, True) for c in cases))
    for i, j in ((0,2), (1,2), (0,1)):
        a, b = point[i], point[j]
        value = a[1]-b[1] if a[1]==a[2] and b[1]==b[2] else None
        gains[f'{ARMS[i]}_minus_{ARMS[j]}'] = dict(db_saved_by_second=value,
            point_grid_bounds_db=finite_bounds(gain_bounds(a, b, True)),
            paired_95_db=paired_interval(gain_bounds(rep[i], rep[j], False) for rep in draws),
            grid_aware_paired_95_db=paired_interval(gain_bounds(rep[i], rep[j], True) for rep in draws))
    return dict(thresholds=estimates, gains=gains)


def verified(seed, db, version, model):
    from physical import frame
    path = study.path(seed, db)
    if not path.is_file():
        raise ValueError(f'Missing trial {path}')
    row = json.loads(path.read_text())
    study.check(row, seed, db, version)
    if row['groups'] != [5462, 5461, 5461]:
        raise ValueError(f'Wrong powers at {seed}, {db}')
    s, imag, labels = frame(model, seed, db/100)
    if labels != row['labels'] or study.digest(s.y) != row['hashes']['real'] or study.digest(imag) != row['hashes']['imaginary']:
        raise ValueError(f'Shared observation failed independent replay at {seed}, {db}')
    if not np.isfinite(row['geometry_seconds']) or row['geometry_seconds']<=0:
        raise ValueError('Expected positive finite geometry time')
    for arm, r in row['arms'].items():
        if not np.isfinite(r['seconds']) or any(type(k) is not int or k<0 for k in [r['native_calls'], *r['rounds']]):
            raise ValueError('Invalid receiver timing or call count')
        if arm in ('complex_native','real_native') and (sum(r['rounds'])!=len(r['action']) or any(c!=1 for _,c in r['action'])):
            raise ValueError('Native cancellation trace differs from the returned list')
        if arm=='transfer38':
            if (any(type(r[k]) is not int or r[k]<0 for k in ('rollback_scl512', 'continuation_scl128', 'terminal_queries')) or
                    r['terminal_queries']>4 or type(r['rate_challenge']) is not bool):
                raise ValueError('Invalid transfer list-width accounting')
    return row


def read_panel(seeds, dbs, version):
    from physical import geometry
    shape = (len(seeds), len(dbs), len(ARMS))
    data = {k: np.empty(shape, dtype=np.int64) for k in (*METRICS, 'native_calls', 'rollback_scl512', 'continuation_scl128',
                                                         'terminal_scl4096')}
    data['time'] = np.empty(shape, dtype=float)
    for k in ('sent_by_class', 'missed_by_class'):
        data[k] = np.empty((*shape, 3), dtype=np.int64)
    for i, seed in enumerate(seeds):
        model = geometry(seed)
        static = dict(positions=study.digest(model.positions), amplitudes=study.digest(model.amplitudes),
                      information=study.digest(model.code.information))
        for j, db in enumerate(dbs):
            r = verified(seed, db, version, model)
            if any(r['hashes'][k]!=v for k,v in static.items()):
                raise ValueError(f'Geometry digest mismatch at {seed}, {db}')
            for a, arm in enumerate(ARMS):
                record = r['arms'][arm]
                for key in (*METRICS, 'sent_by_class', 'missed_by_class'):
                    data[key][i,j,a] = record['metrics'][key]
                data['time'][i,j,a] = record['seconds']+r['geometry_seconds']
                data['native_calls'][i,j,a] = record['native_calls']
                for key in ('rollback_scl512', 'continuation_scl128'):
                    data[key][i,j,a] = record[key] if arm=='transfer38' else 0
                data['terminal_scl4096'][i,j,a] = (record['terminal_queries']+int(record['rate_challenge'])
                                                   if arm=='transfer38' else 0)
    return data


def ratio_interval(numerator, denominator, weights):
    draws = (weights @ numerator)/(weights @ denominator)
    return dict(ratio_of_means=float(numerator.sum()/denominator.sum()), paired_95=interval(draws, draws))


def inside(ci, lo, hi):
    return all(v is not None for v in ci) and lo <= ci[0] <= ci[1] <= hi


def decision(energy, costs):
    def threshold(gains, value):
        return all(g['paired_95_db'][0] is not None and g['paired_95_db'][0]>value for g in gains)
    estimates = energy['thresholds']
    native = estimates['complex_native']
    calibrated = native['snr_db'] is not None and inside(native['bootstrap_95_db'], 2.5, 2.9)
    gains = [energy['gains'][f'{arm}_minus_transfer38'] for arm in ARMS[:2]]
    comparable = all(g['db_saved_by_second'] is not None for g in gains)
    return dict(native_calibrated=calibrated,
                native_grid_aware_interval_in_calibration_band=inside(native['grid_aware_95_db'], 2.5, 2.9),
                competitive_energy=calibrated and comparable and threshold(gains, 0.),
                point_saving_above_0p10_db_against_both=comparable and all(g['db_saved_by_second']>.1 for g in gains),
                charged_mean_time_within_2x_against_both=all(r['ratio_of_means']<=2. for r in costs.values()),
                cost_only=calibrated and comparable and threshold(gains, -.1) and all(r['paired_95'][1]<1. for r in costs.values()))


def analyze(dbs, data, draws=DRAWS):
    grid = np.asarray(dbs)/100
    losses = data['list_misses']
    frames, points, arms = losses.shape
    weights = np.random.default_rng(440502).multinomial(frames, np.full(frames,1/frames), size=draws)
    energy = crossings(losses, grid, weights)
    copies = crossings(data['count_misses'], grid, weights)
    central = dbs.index(270)
    time = data['time'][:,central]
    costs = {arm: ratio_interval(time[:,2], time[:,j], weights) for j,arm in enumerate(ARMS[:2])}
    cells = {}
    for j, db in enumerate(dbs):
        cells[str(db)] = {}
        for a, arm in enumerate(ARMS):
            sent = data['sent_by_class'][:,j,a].sum(0)
            missed = data['missed_by_class'][:,j,a].sum(0)
            ls = losses[:,j,a]
            ts = data['time'][:,j,a]
            rep = weights @ ls / (frames*250)
            totals = {k:int(data[k][:,j,a].sum()) for k in (*METRICS, 'native_calls', 'rollback_scl512',
                                                              'continuation_scl128','terminal_scl4096')}
            cells[str(db)][arm] = dict(totals=totals, users=250*frames, list_pupe=totals['list_misses']/(250*frames),
                count_pupe=totals['count_misses']/(250*frames), frame_bootstrap_list_pupe_95=interval(rep,rep),
                severe_frames=int(np.sum(ls>=125)), sent_by_class=sent.tolist(), list_misses_by_class=missed.tolist(),
                list_pupe_by_class=[int(m)/int(s) if s else None for m,s in zip(missed,sent,strict=True)],
                charged_seconds_mean=float(ts.mean()), charged_seconds_p95=float(np.quantile(ts,.95)))
    return dict(frames_per_energy=frames, users_per_energy=frames*250, grid_cdb=dbs, bootstrap_draws=draws,
                published_anchor_db=2.70, list_crossings=energy, count_crossings=copies, cells=cells,
                charged_time_ratios_transfer_over_control_at_2p70_db=costs, decision=decision(energy, costs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=study.OUT/'analysis.json')
    args = p.parse_args()
    version = study.release()
    dbs = study.plan(4, version)
    if 270 not in dbs or set(study.SCOUT)&set(study.CONFIRM) or len(study.CONFIRM)!=256:
        raise ValueError('Invalid confirmation grid/source')
    expected = {study.path(seed,db) for seed in study.CONFIRM for db in dbs}
    found = set((study.OUT/'confirm').glob('*/*.json'))
    if found != expected:
        raise ValueError(f'Incomplete or extraneous confirmation panel ({len(expected-found)} missing, {len(found-expected)} extra)')
    result = analyze(dbs, read_panel(study.CONFIRM, dbs, version))
    result['release'] = version
    if args.output.exists():
        if json.loads(args.output.read_text()) != result:
            raise ValueError('Existing analysis differs from regenerated result')
    else:
        study.save(args.output, result)
    print(json.dumps(result['decision'], indent=2))
    print(args.output)


if __name__=='__main__':
    main()
