"""Complete tagged projected-sign ranking with the unchanged sparse-serial native and count tail."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,read,write
from framework.polar_tractable import Work
import native_complete
from native_serial import OnlineMoments
from native_model import conditional_update
from innovation_dual import components
from projected import ranks


def native(s):
    start=time.perf_counter();m=s.model;r=s.y.copy();work=Work(m);accepted={};collected=set();rounds=[];calls=0;high_rounds=0
    fixed=np.array(m.keys,dtype=object)==0;structure=None
    for step in range(30):
        h=s.k-len(accepted)
        if not h:break
        density=m.code.n/m.n;high=h>1 and (density==1 or -(h-1)*math.log1p(-density)>=math.log(2.))
        if high:
            if structure is None:
                components.cache_clear();structure=components(tuple(m.keys))
            law=OnlineMoments(m.positions,m.amplitudes,fixed,m.n,r,s.noise_var,h)
            score=ranks(law,structure,None);conditional_update(law);queue=np.argsort(-score,kind='stable')[:h+5];high_rounds+=1
        else:queue=work.patterns(r,h+5)
        current=[]
        for p in queue:
            llr=law.llr(p) if high else 2*m.amplitudes[p]*r[m.positions[p]]/(s.noise_var+(h-1)/m.n)
            pay,_=m.code.decode_list(llr);calls+=1;legal=[m.word(p,u) for u in pay];collected.update(legal)
            if legal and legal[0] not in accepted:
                w=legal[0];current.append(w);accepted[w]=step
                if high:
                    p0,x=m.symbols(w);r[m.positions[p0]]-=x;law.identify(p0)
                if len(accepted)==s.k:break
        rounds.append(len(current))
        if not current:break
        if not high:
            for w in current:
                p,x=m.symbols(w);r[m.positions[p]]-=x
    return accepted,dict(calls=calls,rounds=rounds,held_rounds=high_rounds,seconds=time.perf_counter()-start,
                         valid_ids=sorted(collected),residual_sha256=hashlib.sha256(r.tobytes()).hexdigest())


def main(panel,lo,hi,db):
    out=native_complete.OUT/panel;out.mkdir(exist_ok=True)
    files=[Path(__file__),HERE/'projected.py',HERE/'projected_design.md',HERE.parent/'innovation_dual.py',HERE.parent/'native_model.py']
    write(out/'projected_full_freeze.json',dict(seeds=[lo,hi],db=db,sources={p.name:digest(p) for p in files}))
    def provider(s,kind):
        assert kind=='projected'
        with patch.object(native_complete.held,'native',native):return native_complete.held.prefix(s)
    with patch.object(native_complete,'prefix',provider):
        for seed in range(lo,hi+1):native_complete.run(seed,['projected'],panel,db)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('lo',type=int);p.add_argument('hi',type=int);p.add_argument('--db',type=float,default=.5)
    a=p.parse_args();main(a.panel,a.lo,a.hi,a.db)
