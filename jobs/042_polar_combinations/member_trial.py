"""Common-member pair retrieval, using only unknown-activity receiver state."""
import argparse
import time
import numpy as np

from frames import OUT,PANELS,counts,frame,read,write
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan
from pair_members import first_member,discover,finish


def stage(panel,seed):
    ref=read(OUT/panel/f'frame_{seed}.json');base=ref['arms']['held_scan_rate']
    h=100-sum(c for _,c in base['fitted']);arms={'base':base}
    if h<2:
        arms.update({k:base for k in ('first','oneway','mutual')});return dict(seed=seed,y=ref['y'],h=h,arms=arms)
    pref=read(OUT/panel/f'prefix_{seed}.json');d=pref['prefix']['held'];s,truth,_=frame(seed)
    out,m=scan(s,dict(d['output']),{k:d[k] for k in ('cancellation_action','bank','complete')})
    out,m=rate(s,out,m);assert sorted(out.items())==[tuple(x) for x in base['action']]
    state=discover(s,m)
    for method in ('first','oneway','mutual'):
        t=time.perf_counter();action,meta=finish(s,out,m,state,method);extra=state['seconds']+time.perf_counter()-t
        arms[method]=dict(**counts(action,truth),**meta['pair_member'],gross=base['seconds']+extra,stage_seconds=extra)
    return dict(seed=seed,y=ref['y'],h=h,p=state['p'],pairs=state['pairs'],member=state['first'],arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['finite','development','A','B']);a=p.parse_args()
    if a.task=='finite':
        rng=np.random.default_rng(1771)
        for _ in range(80):
            pairs=[(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)];logs=rng.normal(size=6)
            direct=[sum(z.count(w)*np.exp(v) for z,v in zip(pairs,logs,strict=True)) for w in range(3)]
            assert first_member(pairs,logs)==np.argmax(direct)
        print('80 exact count decisions including diagonal pairs')
    else:
        directory=OUT/'member'/a.task;directory.mkdir(exist_ok=True,parents=True)
        for seed in PANELS[a.task]:
            write(directory/f'{seed}.json',stage(a.task,seed));print(seed,flush=True)
