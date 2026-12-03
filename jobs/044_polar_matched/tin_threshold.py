"""Run the prospectively gated shortlist TIN reconstruction on Job 044's frozen confirmation grid."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import analyze
import physical
import study
import tin_control as tin

OUT = study.OUT/'tin_confirm'


def passed(versions):
    rows = [json.loads((tin.OUT/f'{seed}.json').read_text()) for seed in tin.SEEDS]
    for seed, row in zip(tin.SEEDS, rows, strict=True):
        tin.audit(row, seed, versions)
    return tin.summarize(rows)['advance']


def checked(row, base, versions):
    if (row['seed']!=base['seed'] or row['db']!=base['db'] or row['hashes']!=base['hashes'] or
            any(row[k]!=v for k,v in versions.items())):
        raise ValueError('Unpaired or changed supplemental receiver or physical frame')
    arm = row['arm']
    groups = np.repeat(np.arange(3),base['groups'])
    if (len(dict(arm['action']))!=len(arm['action']) or any(c!=1 for _,c in arm['action']) or
            arm['metrics']!=study.summary(base['labels'], arm['action'], groups) or sum(arm['rounds'])!=len(arm['action']) or
            arm['calls']<sum(arm['rounds']) or not np.isfinite(arm['seconds']) or arm['seconds']<=0 or
            not np.isfinite(row['geometry_seconds']) or row['geometry_seconds']<=0):
        raise ValueError('Invalid supplemental action, trace or cost')


def trial(seed, dbs, versions):
    start = time.perf_counter()
    m = physical.geometry(seed)
    setup = time.perf_counter()-start
    static = dict(positions=study.digest(m.positions),amplitudes=study.digest(m.amplitudes),information=study.digest(m.code.information))
    for db in dbs:
        base = json.loads(study.path(seed,db).read_text())
        study.check(base,seed,db,versions['receiver_release'])
        path = OUT/str(seed)/f'{db}.json'
        if path.exists():
            checked(json.loads(path.read_text()),base,versions)
            continue
        s, imag, labels = physical.frame(m,seed,db/100)
        hashes = dict(**static,real=study.digest(s.y),imaginary=study.digest(imag))
        if labels!=base['labels'] or hashes!=base['hashes']:
            raise ValueError('Cross-job observation mismatch')
        start = time.perf_counter()
        action, meta = tin.shortlist_native(s,imag)
        elapsed = time.perf_counter()-start
        pairs = sorted(action.items())
        metrics = study.summary(labels,pairs,np.repeat(np.arange(3),base['groups']))
        row = dict(seed=seed,db=db,**versions,hashes=hashes, geometry_seconds=setup,
                   arm=dict(action=pairs,metrics=metrics,rounds=meta['rounds'],calls=meta['calls'],seconds=elapsed))
        if study.digest(s.y)!=hashes['real'] or study.digest(imag)!=hashes['imaginary']:
            raise ValueError('Supplement receiver mutated a shared observation')
        checked(row,base,versions)
        study.save(path,row)


def crossings(losses, grid, weights, names):
    # The frozen primary analysis has three fixed labels; relabel its three column positions explicitly.
    estimate = analyze.crossings(losses,grid,weights)
    labels = dict(zip(study.ARMS,names,strict=True))
    thresholds = {labels[name]:value for name,value in estimate['thresholds'].items()}
    gains = {}
    for pair,value in estimate['gains'].items():
        first,second = pair.split('_minus_')
        gains[f'{labels[first]}_minus_{labels[second]}'] = value
    return dict(thresholds=thresholds,gains=gains)


def merge(dbs,versions):
    # Use the same three-arm crossing routine and pairing, with the heatmap order explicit below.
    names = ('shortlist_native','complex_native','transfer38')
    shape = len(study.CONFIRM),len(dbs),len(names)
    ls = np.empty(shape,dtype=int)
    copies = np.empty_like(ls)
    false = np.empty_like(ls)
    calls = np.empty_like(ls)
    times = np.empty(shape)
    missed_class = np.empty((*shape,3),dtype=int)
    sent_class = np.empty_like(missed_class)
    for i,seed in enumerate(study.CONFIRM):
        for j,db in enumerate(dbs):
            base = json.loads(study.path(seed,db).read_text())
            study.check(base,seed,db,versions['receiver_release'])
            row = json.loads((OUT/str(seed)/f'{db}.json').read_text())
            checked(row,base,versions)
            for k,arm in enumerate(names):
                item = row['arm'] if k==0 else base['arms'][arm]
                ls[i,j,k] = item['metrics']['list_misses']
                copies[i,j,k] = item['metrics']['count_misses']
                false[i,j,k] = item['metrics']['false_copies']
                calls[i,j,k] = item['calls'] if k==0 else item['native_calls']
                times[i,j,k] = item['seconds']+(row['geometry_seconds'] if k==0 else base['geometry_seconds'])
                for array,key in ((missed_class,'missed_by_class'),(sent_class,'sent_by_class')):
                    array[i,j,k] = item['metrics'][key]
    n = len(study.CONFIRM)
    weights = np.random.default_rng(440502).multinomial(n,np.full(n,1/n),size=analyze.DRAWS)
    grid = np.array(dbs)/100
    cells = {db:{a:dict(list_misses=int(ls[:,j,k].sum()),count_misses=int(copies[:,j,k].sum()),
                        false_copies=int(false[:,j,k].sum()),native_calls=int(calls[:,j,k].sum()),
                        severe_frames=int(np.sum(ls[:,j,k]>=125)),time_mean=float(times[:,j,k].mean()),
                        time_p95=float(np.quantile(times[:,j,k],.95)),missed_by_class=missed_class[:,j,k].sum(0).tolist(),
                        sent_by_class=sent_class[:,j,k].sum(0).tolist()) for k,a in enumerate(names)} for j,db in enumerate(dbs)}
    list_results = crossings(ls,grid,weights,names)
    alt = list_results['thresholds']['shortlist_native']
    return dict(**versions,grid_cdb=dbs,frames_per_energy=n,users_per_energy=n*250,
                list_crossings=list_results,count_crossings=crossings(copies,grid,weights,names),cells=cells,
                shortlist_calibrated=alt['snr_db'] is not None and analyze.inside(alt['bootstrap_95_db'],2.5,2.9))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['pilot','confirm','merge'])
    p.add_argument('shard',type=int,nargs='?')
    args = p.parse_args()
    versions = tin.version()
    if args.phase=='pilot':
        if args.shard is None or not 1<=args.shard<=len(tin.SEEDS):
            p.error('Expected one pilot seed index')
        tin.trial(tin.SEEDS[args.shard-1],versions)
    elif passed(versions):
        grid = study.plan(4,versions['receiver_release'])
        if args.phase=='confirm':
            if args.shard is None or not 1<=args.shard<=len(study.CONFIRM):
                p.error('Expected one confirmation seed index')
            trial(study.CONFIRM[args.shard-1],grid,versions)
        else:
            result = merge(grid,versions)
            target = OUT/'analysis.json'
            if target.exists():
                if json.loads(target.read_text()) != json.loads(json.dumps(result)):
                    raise ValueError('Supplement merge differs from existing result')
            else:
                study.save(target,result)
    else:
        print('Supplement pilot did not pass the frozen gate')
