"""Independent dense update checks, native mechanism screen and complete paired readout."""
import argparse
import copy
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from frames import OUT,counts,frame,write
from framework.polar_held_interference import prefix
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario
from framework.polar_two_raw import finish
from queue42 import MagnitudeQueue,native
from native_serial import native as reference


def finite():
    rng=np.random.default_rng(124)
    for j in range(40):
        pos=np.stack([rng.choice(32,6,replace=False) for _ in range(21)])
        r=rng.integers(-4,5,32).astype(float)
        q=MagnitudeQueue(pos,32);q.start(r,pos)
        seen=[]
        for _ in range(len(pos)):
            direct=np.abs(r[pos]).sum(axis=1);direct[seen]=-np.inf
            assert np.array_equal(q.score,direct)
            p=q.next();assert p==int(np.argmax(direct));seen.append(p)
            t=pos[rng.integers(len(pos))]
            old=r[t];r[t]=old-rng.integers(-3,4,len(t))
            q.update(t,np.abs(r[t])-np.abs(old))
    print("840 dense versus sparse order and score checks",flush=True)


def run(panel,seed):
    s,labels,g=frame(seed);results={}
    kinds=('fixed','dynamic') if seed%2 else ('dynamic','fixed')
    for kind in kinds:
        provider=native if kind=='dynamic' else lambda sc,first_only=False:reference(sc,'online',first_only)
        if panel=='first':
            model=copy.copy(s.model)
            c=model.code;model.code=RepetitionPolarCode(model.b,c.n,c.crc_bits,128)
            internal=PolarScenario(model,s.y,s.k,s.noise_var)
            choices,meta=provider(internal,first_only=True)
            action={w:1 for w in choices};seconds=meta['seconds']
            qmeta=meta
        else:
            with patch('framework.polar_held_interference.native',provider):
                start=time.perf_counter();o,m=prefix(s);action,meta=finish(s,o,m);seconds=time.perf_counter()-start
            qmeta=m['native']
            assert meta['complete']
        results[kind]=dict(**counts(action,labels),seconds=seconds,geometry=g,calls=qmeta['calls'],rounds=qmeta['rounds'],
                           build=qmeta.get('queue_build_seconds',0),update=qmeta.get('queue_update_seconds',0))
    return dict(seed=seed,arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['finite','first','dev','freshA','freshB'])
    a=p.parse_args()
    if a.panel=='finite':finite()
    else:
        panel=OUT/'queue'/a.panel;panel.mkdir(parents=True,exist_ok=True)
        lo,hi={'first':(7101,7112),'dev':(7113,7128),'freshA':(986001,986032),'freshB':(986101,986132)}[a.panel]
        for seed in range(lo,hi+1):
            write(panel/f'{seed}.json',run(a.panel,seed));print(seed,flush=True)
