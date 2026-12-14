"""Two registered output actions, compared under the same physical count surrogate."""
import argparse
from collections import Counter
import time

from frames import catalogue, counts, frame, read, write
from cross_energy import ENERGIES, ROOT
from box import box_action
from framework.polar_full_pattern import CountBank


def compare(seed, energy):
    source = ROOT / f'{seed}_{energy}.json'
    s, labels, geometry = frame(seed, energy)
    cached = read(source) if source.exists() else None
    data = {}
    names = ('DEC-38','DEC-39') if (seed + (energy == .5)) % 2 else ('DEC-39','DEC-38')
    for name in names:
        start = time.perf_counter()
        output, meta = catalogue(name, s)
        assert meta['complete']
        data[name] = dict(**counts(output, labels), seconds=geometry + time.perf_counter() - start)
        if cached is not None:
            assert dict(data[name]['action']) == dict(cached['arms'][name]['action']) and labels == cached['labels']
    if cached is None:
        write(source, dict(seed=seed, energy=energy, geometry=geometry, labels=labels, arms=data))
    a, b = [Counter(dict(data[k]['action'])) for k in ('DEC-38', 'DEC-39')]
    start = time.perf_counter()
    if a != b:
        bank = CountBank(s, sorted(a.keys() | b.keys()))
        selected = max((a, b), key=lambda c: bank.objective(bank.vector(c)))
        output, meta = box_action(s, bank, a, b)
    else:
        output, selected, meta = a, a, dict(volume=1, states=1, fallback=False)
    elapsed = time.perf_counter() - start
    comparator = data['DEC-38' if energy == .25 else 'DEC-39']
    # Catalogue totals include the very same geometry in both complete calls.
    cost_upper = sum(z['seconds'] for z in data.values()) + elapsed
    shared = cost_upper - geometry
    return dict(seed=seed, energy=energy, baseline=comparator, box=counts(output, labels), physical=counts(selected, labels),
                selection_seconds=elapsed, cost_upper=cost_upper, shared_cost=shared, **meta)


def summary():
    for energy in ENERGIES:
        pieces = []
        for first in (997811, 997823):
            rows = [read(ROOT / f'box_{seed}_{energy}.json') for seed in range(first, first+12)]
            totals = {arm: [sum(z[arm][k] for z in rows) for k in ('misses','false')] for arm in ('baseline','physical','box')}
            diffs = [z['baseline']['misses'] - z['box']['misses'] for z in rows]
            ratio = sum(z['shared_cost'] if z['shared_cost'] is not None else z['cost_upper'] for z in rows) / sum(z['baseline']['seconds'] for z in rows)
            pieces.append(dict(totals=totals, saving=sum(diffs), best=max(0,*diffs), wins=sum(v>0 for v in diffs), losses=sum(v<0 for v in diffs),
                               time_ratio_or_upper=ratio, fallback=sum(z['fallback'] for z in rows)))
        leave_best=sum(p['saving'] for p in pieces)-max(p['best'] for p in pieces)
        passed=leave_best>0 and all(p['saving']>0 and p['totals']['box'][1]-p['totals']['baseline'][1]<=p['saving']
                                      and p['time_ratio_or_upper']<=2 for p in pieces)
        print(energy,pieces,'leave best',leave_best,'passed',passed,flush=True)
        write(ROOT / f'reconciliation_{energy}.json',dict(groups=pieces, leave_best=leave_best,passed=passed))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,choices=range(4))
    args=parser.parse_args()
    if args.worker is None:
        summary()
    else:
        for seed in range(997811+args.worker,997835,4):
            for energy in ENERGIES:
                path=ROOT / f'box_{seed}_{energy}.json'
                if not path.exists():
                    write(path,compare(seed,energy))
