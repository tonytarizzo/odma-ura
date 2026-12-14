"""Paired geometry, standardized noise and complete-encoder energy sensitivity."""
import argparse
from pathlib import Path
import sys
import time
from unittest.mock import patch

from frames import OUT, ROOT, catalogue, counts, digest, held_prefix, read, rollback_frames, scalar_prefix, write
sys.path.insert(0,str(ROOT/'jobs/039_polar_paper'))
from paper_curve import make_frame, make_geometry
from trial import FINISHERS, challenge


def physical(seed,encoding,cdb):
    if encoding=='flat':
        model,g=make_geometry(100,seed)
    else:
        t=time.perf_counter();model,_=rollback_frames.geometry(seed);g=time.perf_counter()-t
    s,truth,hashes=make_frame(model,100,seed,cdb)
    return s,truth,hashes,g


def complete(seed,encoding,cdb,choice):
    s,truth,hashes,g=physical(seed,encoding,cdb);arms={}
    def note(key,act,seconds):
        arms[key]=dict(**counts(act,truth),seconds=seconds,gross=seconds+g)
    ordinary=rollback_frames.native
    def observed(s):
        a,m=ordinary(s);note('native',{int(w):1 for w in a},m['seconds']);return a,m
    with patch.object(rollback_frames,'native',observed):
        t=time.perf_counter();a,m=catalogue('DEC-35',s);note('original',a,time.perf_counter()-t)
    for name in (('held','scalar') if seed%2 else ('scalar','held')):
        t=time.perf_counter()
        baseline,m=(held_prefix if name=='held' else scalar_prefix)(s)
        prefix=time.perf_counter()-t
        methods={'two'} if name=='scalar' else {'magnitude',choice.split('_')[1]}
        for method in sorted(methods):
            t=time.perf_counter();a,meta=FINISHERS[method](s,baseline,m);cost=prefix+time.perf_counter()-t
            note(name+'_'+method,a,cost)
            if name=='held' and method==choice.split('_')[1]:
                t=time.perf_counter();a,meta=challenge(s,a,meta);note(choice,a,cost+time.perf_counter()-t)
            assert meta['complete']
    return dict(seed=seed,encoding=encoding,cdb=cdb,hashes=hashes,geometry_seconds=g,arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['freeze','run','reduce'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();out=OUT/'energy';out.mkdir(exist_ok=True)
    seeds=list(range(985001,985025));cells=[('balanced',25),('balanced',40),('flat',40)]
    plan=dict(seeds=seeds,cells=[list(c) for c in cells],choice=read(OUT/'development'/'summary.json')['nomination'],
              source=digest(Path(__file__)))
    if a.task=='freeze':write(out/'freeze.json',plan)
    else:
        assert read(out/'freeze.json')==plan
        if a.task=='run':
            for j,seed in enumerate(seeds):
                for k in range(len(cells)):
                    if (3*j+k)%a.workers!=a.worker:continue
                    encoding,cdb=cells[(j+k)%3]
                    receipt=out/f'{seed}_{encoding}_{cdb}.json'
                    write(receipt,complete(seed,encoding,cdb,plan['choice']));print(receipt.name,flush=True)
        else:
            table={}
            for seed in seeds:
                rows=[read(out/f'{seed}_{e}_{c}.json') for e,c in cells]
                for key in ('bits_sha256','standard_noise_sha256','positions_sha256','information_sha256'):
                    assert len({r['hashes'][key] for r in rows})==1
                assert rows[0]['hashes']['amplitudes_sha256']==rows[1]['hashes']['amplitudes_sha256']
                assert rows[1]['hashes']['amplitudes_sha256']!=rows[2]['hashes']['amplitudes_sha256']
                for r in rows:
                    group=table.setdefault(f"{r['encoding']}_{r['cdb']}",{})
                    for key,arm in r['arms'].items():
                        vals=group.setdefault(key,dict(misses=0,false=0,seconds=0))
                        for fld in ('misses','false'):vals[fld]+=arm[fld]
                        vals['seconds']+=arm['gross']
            write(out/'summary.json',table);print(table)
