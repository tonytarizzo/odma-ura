"""Check the fixed-energy ordering on twelve new paired geometries."""
import argparse
import hashlib
import time

from frames import OUT, catalogue, counts, frame, read, write

SEEDS = range(997811, 997823)
ENERGIES = (0.25, 0.5)
ROOT = OUT / 'cross_energy'


def case(seed, energy):
    scenario, labels, geometry = frame(seed, energy)
    fingerprint = hashlib.sha256(scenario.y.tobytes()).hexdigest()
    rows = {}
    arms = ('DEC-38', 'DEC-39') if (seed + (energy == .5)) % 2 else ('DEC-39', 'DEC-38')
    for decoder in arms:
        start = time.perf_counter()
        action, meta = catalogue(decoder, scenario)
        assert meta['complete'] and hashlib.sha256(scenario.y.tobytes()).hexdigest() == fingerprint
        rows[decoder] = dict(**counts(action, labels), seconds=time.perf_counter() - start + geometry)
    return dict(seed=seed, energy=energy, observation=fingerprint, labels=labels, arms=rows)


def summarize():
    results = {}
    for energy, chosen in zip(ENERGIES, ('DEC-38', 'DEC-39')):
        alternative = 'DEC-39' if chosen == 'DEC-38' else 'DEC-38'
        rows = [read(ROOT / f'{seed}_{energy}.json')['arms'] for seed in SEEDS]
        totals = {d: {key: sum(r[d][key] for r in rows) for key in ('misses', 'false', 'seconds')} for d in (chosen, alternative)}
        diffs = [r[alternative]['misses'] - r[chosen]['misses'] for r in rows]
        wins = sum(d > 0 for d in diffs)
        leave_best = sum(diffs) - max(0, *diffs)
        extra_false = totals[chosen]['false'] - totals[alternative]['false']
        results[str(energy)] = dict(arms=totals, chosen=chosen, wins=wins, losses=sum(d < 0 for d in diffs),
                                    leave_best=leave_best, saved=sum(diffs), passed=wins >= 2 and leave_best > 0 and extra_false <= sum(diffs))
    for seed in SEEDS:
        assert read(ROOT / f'{seed}_0.25.json')['labels'] == read(ROOT / f'{seed}_0.5.json')['labels']
    write(ROOT / 'summary.json', results)
    print(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=int, choices=range(4))
    args = parser.parse_args()
    if args.worker is None:
        summarize()
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS[args.worker::4]:
            for energy in ENERGIES:
                path = ROOT / f'{seed}_{energy}.json'
                if not path.exists():
                    write(path, case(seed, energy))
