"""Independent readback of complete-receiver actions, case pairing and uncertainty."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import binomtest

from chip_receiver import native
from chip_trial import RepetitionPolarCode, geometry, make_frame
from framework.polar_held_interference import run as held_receiver
from framework.polar_catalogue import run as catalogued
from framework.polar_terminal_query import run as terminal_magnitude
from framework.polar_tractable import PolarScenario
import rollback_frames


def native_equivalence():
    model, _ = geometry(7113)
    s, _ = make_frame(model, 7113, 0)
    rep = copy.copy(model)
    rep.code = RepetitionPolarCode(model.b, model.code.n, model.code.crc_bits, 128)
    s = PolarScenario(rep, s.y, s.k, s.noise_var, s.sampling)
    originals, a = rollback_frames.native(s)
    replay, b = native(s, 'ordinary')
    assert list(originals.items()) == list(replay.items())
    keys = ('calls', 'rounds', 'valid_ids', 'residual_sha256')
    assert all(a[k] == b[k] for k in keys)
    return dict(seed=7113, rounds=a['rounds'], calls=a['calls'], valid_ids=len(a['valid_ids']), residual=a['residual_sha256'])


def portable(panel, seeds):
    rows = []
    for seed in seeds:
        model,_ = geometry(seed)
        s,_ = make_frame(model,seed,0)
        row = json.loads((panel/f'frame_{seed}.json').read_bytes())
        assert row['y'] == hashlib.sha256(s.y.tobytes()).hexdigest()
        saved = row['arms']['held']
        counts,meta = held_receiver(s)
        assert meta['complete'] and counts == dict(saved['action']) and meta['bank'] == saved['bank']
        assert meta['native_accepted'] == saved['native_accepted'] and meta['native']['rounds'] == saved['native_rounds']
        assert meta['native']['calls'] == saved['native_calls'] and meta['continuation']['actual_scl_calls'] == saved['continuation_calls']
        assert (meta['terminal_query'] is not None) == bool(saved['terminal_calls'])
        rows.append(dict(seed=seed, native_calls=saved['native_calls'], continuation_calls=saved['continuation_calls'],
                         bank=len(meta['bank']),output=sum(counts.values()),seconds=meta['total_seconds']))
    return rows


def global_control(root):
    panels = {}
    values = []
    for label in ('a','b'):
        source, control = root/f'chip_{label}', root/f'global_{label}'
        freeze = json.loads((control/'freeze.json').read_bytes())
        assert freeze['kind']=='global' and freeze['seeds']==json.loads((source/'freeze.json').read_bytes())['seeds']
        for file,expected in json.loads((control/'activity_source_hashes.json').read_bytes()).items():
            assert hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()==expected
        rows = []
        for seed in freeze['seeds']:
            g = json.loads((control/f'frame_{seed}.json').read_bytes())
            original = json.loads((source/f'frame_{seed}.json').read_bytes())
            assert g['seed']==original['seed'] and g['y']==original['y'] and g['labels']==original['labels']
            truth, counts = Counter(g['labels']), Counter(dict(g['action']))
            assert (truth-counts).total()==g['misses'] and (counts-truth).total()==g['false']
            # Both isolated controls pay their own receiver; one common measured geometry price per physical case.
            arms = {k:dict(misses=v['misses'],false=v['false'],seconds=v['wall_with_geometry']) for k,v in original['arms'].items()}
            arms['global'] = dict(misses=g['misses'],false=g['false'],seconds=g['wall']+original['geometry_seconds'])
            rows.append(arms)
        panels[label] = rows
        values.extend(rows)
    result = {}
    for name,rows in list(panels.items())+[('pooled',values)]:
        comparisons = {}
        for k in ('ordinary','held','wide'):
            d = [r[k]['misses']-r['global']['misses'] for r in rows]
            comparisons[k] = dict(saved=sum(d),leave_best=sum(d)-max(0,*d),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d))
        totals = {k:{j:sum(r[k][j] for r in rows) for j in ('misses','false','seconds')} for k in rows[0]}
        result[name] = dict(frames=len(rows),totals=totals,comparisons=comparisons)
    return result


def catalogue_cost(root):
    """The first four cases per cohort also time the supported cold catalogue entry."""
    rows = []
    for label, begin in [('a',973001),('b',973049)]:
        for seed in range(begin,begin+4):
            tic, cpu = time.perf_counter(), time.process_time()
            model,_ = geometry(seed)
            geo,geo_cpu = time.perf_counter()-tic,time.process_time()-cpu
            s,labels = make_frame(model,seed,0)
            saved = json.loads((root/f'chip_{label}'/f'frame_{seed}.json').read_bytes())
            assert labels==saved['labels'] and hashlib.sha256(s.y.tobytes()).hexdigest()==saved['y']
            row = {}
            for key in (('ordinary','held') if seed%2 else ('held','ordinary')):
                tic, cpu = time.perf_counter(),time.process_time()
                if key=='ordinary':
                    counts,meta = terminal_magnitude(s,selector='magnitude')
                else:
                    counts,meta = catalogued("DEC-36",s)
                row[key] = dict(seconds=time.perf_counter()-tic+geo,cpu=time.process_time()-cpu+geo_cpu)
                ref = saved['arms'][key]
                assert meta['complete'] and counts==dict(ref['action']) and meta['bank']==ref['bank']
                assert meta['native']['calls']==ref['native_calls'] and meta['continuation']['actual_scl_calls']==ref['continuation_calls']
            rows.append(dict(seed=seed,arms=row))
    totals = {k:{m:sum(r['arms'][k][m] for r in rows) for m in ('seconds','cpu')} for k in ('ordinary','held')}
    return dict(rows=rows,totals=totals)


def verify(panels):
    rng = np.random.default_rng(41035)
    all_rows, checks, shas = [], [], set()
    expected = {'development':list(range(7113,7129)), 'fresh_a':list(range(973001,973049)), 'fresh_b':list(range(973049,973097))}
    names = []
    for panel in panels:
        freeze = json.loads((panel/'freeze.json').read_bytes())
        names.append(freeze['panel'])
        assert freeze['seeds'] == expected[freeze['panel']]
        shas.add(tuple(sorted(freeze['sources'].items())))
        rows = [json.loads((panel/f'frame_{seed}.json').read_bytes()) for seed in freeze['seeds']]
        for r in rows:
            truth = Counter(r['labels'])
            assert truth.total() == 100
            for a in r['arms'].values():
                counts = dict(a['action'])
                assert len(counts) == len(a['action']) and 0 <= sum(counts.values()) <= 100
                assert all(type(w) is int and 0 <= w < 2**100 and type(c) is int and c > 0 for w,c in counts.items())
                assert set(counts) <= set(a['bank'])
                matches = sum(min(counts.get(w, 0), t) for w,t in truth.items())
                assert 100-matches == a['misses'] and sum(counts.values())-matches == a['false']
                assert sum(t for w,t in truth.items() if w not in a['bank']) == a['bank_missing']
        all_rows.extend(rows)
        contrasts = {}
        for comparator in ('ordinary','wide'):
            difference = [r['arms'][comparator]['misses']-r['arms']['held']['misses'] for r in rows]
            extra_false = sum(r['arms']['held']['false']-r['arms'][comparator]['false'] for r in rows)
            ratio = sum(r['arms']['held']['wall_with_geometry'] for r in rows)/sum(r['arms'][comparator]['wall_with_geometry'] for r in rows)
            contrasts[comparator] = dict(saved=sum(difference),wins=sum(d>0 for d in difference),extra_false=extra_false,ratio=ratio)
        checks.append(dict(panel=panel.name, frames=len(rows),differences=contrasts,
                           pass_cohort=all(v['saved']>0 and v['wins']>=2 and v['extra_false']<=v['saved'] and v['ratio']<=2
                                           for v in contrasts.values())))
    assert len(shas) == 1 and len({r['seed'] for r in all_rows}) == len({r['y'] for r in all_rows}) == len(all_rows)
    arms = ('ordinary', 'held', 'wide')
    stats = {}
    for arm in arms:
        v = [r['arms'][arm] for r in all_rows]
        stats[arm] = {k:sum(a[k] for a in v) for k in ('misses','false','bank_missing','native_misses','native_false','wall_with_geometry')}
        stats[arm]['median_seconds'] = np.median([a['wall_with_geometry'] for a in v])
    comparisons = {}
    for other in ('ordinary', 'wide'):
        delta = np.array([r['arms'][other]['misses']-r['arms']['held']['misses'] for r in all_rows])
        draws = rng.integers(len(delta), size=(20000,len(delta)))
        plus, minus = np.count_nonzero(delta>0), np.count_nonzero(delta<0)
        interval = np.quantile(delta[draws].mean(1), [.025,.975])
        comparisons[other] = dict(wins=int(plus), losses=int(minus), ties=int(len(delta)-plus-minus),
            sign_test=float(binomtest(plus,plus+minus,.5).pvalue) if plus+minus else 1., saved_count=int(delta.sum()),
            leave_best=int(delta.sum()-max(0,max(delta))), interval_percentage_points=interval.tolist(),
            wall_ratio=stats['held']['wall_with_geometry']/stats[other]['wall_with_geometry'])
    patterns_repeated = sum(len({w>>87 for w in r['labels']}) < 100 for r in all_rows)
    gate = (set(names)=={'fresh_a','fresh_b'} and all(p['pass_cohort'] for p in checks) and all(v['leave_best']>0 for v in comparisons.values())
            and all(v['wall_ratio']<=2 for v in comparisons.values()))
    return dict(checks=checks, fresh_gate=gate, totals=stats, comparisons=comparisons, frames_sharing_placement=patterns_repeated,
                frames_repeating_message=sum(len(set(r['labels'])) < 100 for r in all_rows))


if __name__ == '__main__':
    if sys.argv[1] == '--native-equivalence':
        print(json.dumps(native_equivalence(), indent=2))
    elif sys.argv[1] == '--portable':
        print(json.dumps(portable(Path(sys.argv[2]),map(int,sys.argv[3:])),indent=2))
    elif sys.argv[1] == '--global-control':
        print(json.dumps(global_control(Path(sys.argv[2])),indent=2))
    elif sys.argv[1] == '--catalogue-cost':
        print(json.dumps(catalogue_cost(Path(sys.argv[2])),indent=2))
    else:
        print(json.dumps(verify([Path(p) for p in sys.argv[1:]]), indent=2))
