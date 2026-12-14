"""Finite dense conditional likelihood comparison and matched native discovery trial."""
import argparse
import copy
from functools import partial
import time
from unittest.mock import patch

import numpy as np

from frames import OUT,counts,frame,write
from folded_queue import FoldedQueue
from framework.polar_held_interference import prefix
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario
from framework.polar_two_raw import finish
from native_combined import native as combined
from native_model import conditional_update
from native_serial import OnlineMoments
from queue42 import native


def finite():
    rng=np.random.default_rng(4431)
    for _ in range(18):
        pos=np.stack([rng.choice(48,8,replace=False) for _ in range(21)])
        amp=rng.uniform(.05,.4,pos.shape); r=rng.normal(size=48)
        m=OnlineMoments(pos,amp,np.arange(8)==7,48,r,.35,6)
        q=FoldedQueue(pos,48);q.set_moments(m)
        for _ in range(12):
            dense=conditional_update(q.frozen,update=False);dense[q.visited]=-np.inf
            np.testing.assert_allclose(q.score,dense,atol=5e-13,rtol=1e-13)
            j=q.next();assert j==int(dense.argmax())
            at=pos[j];old=r[at];r[at]=old-rng.choice([-1,1],8)*amp[j]
            q.replace(at,old,r[at])
    print('216 dense re-evaluations and ranked next queries',flush=True)


def run(panel,seed):
    s,truth,g=frame(seed);res={}
    providers={'fixed':combined,'dynamic':native,'folded':partial(native,folded=True)}
    keys=list(providers);keys=keys[seed%3:]+keys[:seed%3]
    for k in keys:
        fn=providers[k]
        if panel=='first':
            model=copy.copy(s.model);c=model.code;model.code=RepetitionPolarCode(model.b,c.n,c.crc_bits,128)
            active,m=fn(PolarScenario(model,s.y,s.k,s.noise_var),first_only=True)
            out={w:1 for w in active};t=m['seconds']
        else:
            with patch('framework.polar_held_interference.native',fn):
                t0=time.perf_counter();o,m0=prefix(s);out,f=finish(s,o,m0);t=time.perf_counter()-t0
            assert f['complete'];m=m0['native']
        res[k]=dict(**counts(out,truth),seconds=t,geometry=g,calls=m['calls'],rounds=m['rounds'])
    return dict(seed=seed,arms=res)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['finite','first','dev','freshA','freshB']);a=p.parse_args()
    if a.panel=='finite':finite()
    else:
        panel=OUT/'folded'/a.panel;panel.mkdir(parents=True,exist_ok=True)
        lo,hi={'first':(7101,7112),'dev':(7113,7128),'freshA':(990001,990032),'freshB':(990101,990132)}[a.panel]
        for seed in range(lo,hi+1):
            write(panel/f'{seed}.json',run(a.panel,seed));print(seed,flush=True)
