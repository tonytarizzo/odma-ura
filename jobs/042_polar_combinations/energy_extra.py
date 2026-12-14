"""Compare the two algebraic native providers on the paired secondary source/noise panel."""
import argparse
import hashlib
import time
from pathlib import Path

from frames import OUT,counts,digest,read,write
from energy import physical
from framework.polar_conditional_serial import prefix as conditional
from framework.polar_serial_repair import prefix as online
from framework.polar_signed_restoration import finish as always
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan
from framework.polar_two_raw import finish as two


def run(seed,encoding,cdb):
    s,truth,source,g=physical(seed,encoding,cdb);arms={}
    def record(k,o,m,seconds):
        assert m['complete'] and set(o)<=set(m['bank'])
        arms[k]=dict(**counts(o,truth),seconds=seconds,gross=seconds+g)
    for k,fn in ((('online',online),('conditional',conditional)) if seed%2 else (('conditional',conditional),('online',online))):
        t=time.perf_counter();o,m=fn(s);common=time.perf_counter()-t
        t=time.perf_counter();q,m2=two(s,o,m);record(k+'_two',q,m2,common+time.perf_counter()-t)
        t=time.perf_counter();q,sc=scan(s,o,m);base=common+time.perf_counter()-t
        for name,action in (('rate',rate),('always',always)):
            t=time.perf_counter();z,m2=action(s,q,sc);record(k+'_scan_'+name,z,m2,base+time.perf_counter()-t)
    return dict(seed=seed,cdb=cdb,encoding=encoding,hashes=source,geometry_seconds=g,arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['freeze','run']);a=p.parse_args()
    out=OUT/'energy_extra';out.mkdir(exist_ok=True)
    files=[Path(__file__),Path(__file__).parents[2]/'framework/polar_conditional_serial.py',Path(__file__).parents[2]/'framework/polar_serial_repair.py']
    spec=dict(sources={x.name:digest(x) for x in files},seeds=list(range(985001,985025)),cells=[['balanced',25],['balanced',40],['flat',40]])
    if a.task=='freeze':write(out/'freeze.json',spec)
    else:
        assert read(out/'freeze.json')==spec
        for seed in spec['seeds']:
            cells=spec['cells'];j=seed-spec['seeds'][0]
            for i in range(3):
                encoding,cdb=cells[(j+i)%3]
                write(out/f'{seed}_{encoding}_{cdb}.json',run(seed,encoding,cdb));print(seed,encoding,cdb,flush=True)
