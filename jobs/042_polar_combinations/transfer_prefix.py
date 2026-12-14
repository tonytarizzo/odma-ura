"""Collect the independently allocated transfer prefixes before scoring their final repair."""
import hashlib
import time

from frames import OUT,frame,write
from framework.polar_serial_repair import prefix

if __name__=='__main__':
    out=OUT/'transfer'/'extra';out.mkdir(parents=True,exist_ok=True)
    for left,right in zip(range(997001,997033),range(997101,997133),strict=True):
        for seed in (left,right):
            s,labels,g=frame(seed);start=time.perf_counter();a,m=prefix(s);t=time.perf_counter()-start
            assert m['complete']
            d=dict(output=sorted(a.items()),bank=m['bank'],cancellation_action=m['cancellation_action'],
                   complete=True,seconds=t,native_calls=m['native']['calls'],native_rounds=m['native']['rounds'])
            write(out/f'{seed}.json',dict(seed=seed,y=hashlib.sha256(s.y.tobytes()).hexdigest(),prefix=d,labels=labels,geometry_seconds=g))
            print(seed,flush=True)
