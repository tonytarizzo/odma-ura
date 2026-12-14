"""Cold complete held, conditional-occupancy and serial native receivers with a common tail."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from frames import counts,frame,write
import framework.polar_held_interference as held
from framework.polar_terminal_query import finish as magnitude
from framework.polar_two_raw import finish as two_raw
from native_serial import native

OUT=ROOT/'results/dec42_study/native'


def prefix(s,kind):
    if kind=='held': return held.prefix(s)
    with patch.object(held,'native',lambda sub: native(sub,kind)):
        return held.prefix(s)


def run(seed,kinds,panel,db=.5):
    s,truth,g=frame(seed,db)
    for k in (kinds if seed%2 else kinds[::-1]):
        target=OUT/panel/f'{k}_{seed}.json'
        if target.exists():continue
        start=time.perf_counter(); output,meta=prefix(s,k); elapsed=time.perf_counter()-start
        assert meta['complete'] and set(output)<=set(meta['bank'])
        prefix_data=dict(output=sorted(output.items()),bank=meta['bank'],cancellation_action=meta['cancellation_action'],complete=True,
                         seconds=elapsed,native_calls=meta['native']['calls'],native_rounds=meta['native']['rounds'],
                         continuation_calls=meta['continuation']['actual_scl_calls'])
        start=time.perf_counter();out2,m2=two_raw(s,output,meta);t2=time.perf_counter()-start
        start=time.perf_counter();out1,m1=magnitude(s,output,meta,'magnitude');t1=time.perf_counter()-start
        row=dict(seed=seed,ebn0=db,kind=k,y=hashlib.sha256(s.y.tobytes()).hexdigest(),labels=truth,geometry_seconds=g,prefix=prefix_data,
                 native=dict(**counts({int(w):1 for w in meta['native_accepted']},truth),seconds=meta['native']['seconds']),
                 raw=dict(**counts(out2,truth),seconds=t2,complete_seconds=elapsed+t2,all_in=g+elapsed+t2),
                 magnitude=dict(**counts(out1,truth),seconds=t1,complete_seconds=elapsed+t1,all_in=g+elapsed+t1))
        write(target,row);print(seed,k,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('lo',type=int);p.add_argument('hi',type=int)
    p.add_argument('kinds',nargs='+',choices=['held','both','online','stale','both_online','both_stale']);p.add_argument('--stride',type=int,default=1);p.add_argument('--db',type=float,default=.5)
    a=p.parse_args();(OUT/a.panel).mkdir(exist_ok=True)
    for seed in range(a.lo,a.hi+1,a.stride):run(seed,a.kinds,a.panel,a.db)
