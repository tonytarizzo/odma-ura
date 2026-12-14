"""Pay for one alternative serial trajectory only on an observed large cardinality deficit."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import time

from frames import OUT,catalogue,counts,frame,write
from framework.polar_full_pattern import CountBank


def choose(s,a,b):
    if sum(b.values())<=sum(a.values()):return a,False
    bank=CountBank(s,sorted(set(a)|set(b)))
    better=bank.objective(bank.vector(Counter(b)))>bank.objective(bank.vector(Counter(a)))
    return (b if better else a),bool(better)


def restart(s,a):
    if 2*(s.k-sum(a.values()))<s.k:return a,dict(trigger=False,swapped=False)
    b,m=catalogue('DEC-39',s);assert m['complete']
    z,take=choose(s,a,b);return z,dict(trigger=True,swapped=take,alternative=sorted(b.items()))


def case(seed,db):
    s,labels,g=frame(seed,db);t=time.perf_counter();a,m=catalogue('DEC-38',s);cost=time.perf_counter()-t
    t=time.perf_counter();b,detail=restart(s,a);extra=time.perf_counter()-t
    return dict(seed=seed,db=db,y=hashlib.sha256(s.y.tobytes()).hexdigest(),geometry_seconds=g,
                base=dict(**counts(a,labels),seconds=g+cost),new=dict(**counts(b,labels),seconds=g+cost+extra),**detail)


if __name__=='__main__':
    db=float(sys.argv[1]);root=OUT/'certified_restart'/str(db);root.mkdir(exist_ok=True,parents=True)
    for seed in range(998501,998525):
        write(root/f'{seed}.json',case(seed,db));print(seed,flush=True)
