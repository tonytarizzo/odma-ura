"""Complete the two interrupted Job 043 loads under a separately identified numerical amendment."""
import argparse
import hashlib

import load_curve as study
from grid_precision import grid_bands
from plot_load import render
from recover_variance import recover_on_error

AFFECTED = (150, 300)
OUT = study.ROOT / 'results/dec43_variance_recovery'


def run_shard(out, original, revision, k, panel, stage, batch):
    start = 2 * batch
    sample = study.seeds(k, panel)[start:start+2]
    grid = study.plan(out, revision, k, stage)['energies_cdb']
    for seed in sample:
        model = None
        for db in grid:
            path = study.row_path(out, k, panel, seed, db)
            if not path.exists():
                previous = study.row_path(study.OUT, k, panel, seed, db)
                if previous.exists():
                    row = study.checked(previous, original, k, seed, db)
                    row['original_receipt_sha256'] = study.parent.sha(previous)
                else:
                    if model is None:
                        model, seconds = study.geometry(seed)
                    with recover_on_error() as events:
                        row = study.case(model, seconds, k, seed, db)
                    row['variance_recoveries'] = events
                row['receiver_release'] = revision
                study.save_once(path, row)
            study.checked(path, revision, k, seed, db)


def merge(out, original, revision, release):
    loads, bands = {}, {}
    for k in study.LOADS:
        root, rev = (out, revision) if k in AFFECTED else (study.OUT, original)
        grid = study.plan(root, rev, k, 4, recompute=True)['energies_cdb']
        loads[str(k)] = study.results(root, rev, k, 'confirm', grid)
        counts = study.collect(root, rev, k, 'confirm', grid)[0]['count_misses']
        bands[str(k)] = grid_bands(k, grid, counts)
    report = dict(B=100, n=30000, target=.05, encoder='balanced, unit energy, 13 placement bits plus 87 payload',
                  metric='missed copies divided by transmitted copies', release=release, preview=False, loads=loads)
    study.equal_file(out/'summary.json', report)
    study.equal_file(out/'grid_precision.json', bands)
    render(report, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('inventory', 'pilot', 'confirm', 'merge'))
    p.add_argument('--round', type=int, choices=range(4), default=0)
    p.add_argument('--shard', type=int)
    args = p.parse_args()
    original = study.receiver_version()
    frozen = study.declaration(original)
    if study.read(study.OUT/'release.json') != frozen:
        raise ValueError('Returned Job 043 release differs from the local scientific inputs')
    hashes = {name: study.parent.sha(study.JOB/name) for name in ('recover_loads.py','recover_variance.py','grid_precision.py')}
    revision = hashlib.sha256((original + ''.join(hashes.values())).encode()).hexdigest()
    release = dict(original_release=frozen, amended_loads=list(AFFECTED), receiver_release=revision, amendment_files=hashes)
    if args.phase == 'inventory':
        print(f'K150/K300 only, receiver release {revision}; reuse available verified pilot receipts.')
        return
    study.equal_file(OUT/'release.json', release)
    if args.phase == 'merge':
        merge(OUT, original, revision, release)
        return
    width = (study.PILOT_FRAMES if args.phase == 'pilot' else study.CONFIRM_FRAMES) // 2
    if args.shard is None or not 1 <= args.shard <= len(AFFECTED) * width:
        p.error('Shards are one-based and must be in the requested array')
    load, batch = divmod(args.shard - 1, width)
    run_shard(OUT, original, revision, AFFECTED[load], args.phase, args.round if args.phase == 'pilot' else 4, batch)


if __name__ == '__main__':
    main()
