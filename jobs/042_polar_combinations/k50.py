"""Fixed flat B100/K50 population with the actual 88-bit payload CRC/polar layout."""
from pathlib import Path
import sys
import time
from unittest.mock import patch

from frames import OUT,ROOT,catalogue,counts,rollback_frames,write
sys.path.insert(0,str(ROOT/'jobs/039_polar_paper'))
from paper_curve import make_geometry,make_frame
from framework.polar_conditional_serial import prefix
from framework.polar_sector_challenge import finish as joined
from framework.polar_signed_restoration import finish as paid
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan


def run(seed):
    model,g=make_geometry(50,seed);s,truth,source=make_frame(model,50,seed,30);arms={}
    native=rollback_frames.native
    def observe(s):
        a,m=native(s);arms['native']=dict(**counts({w:1 for w in a},truth),seconds=m['seconds'])
        return a,m
    with patch.object(rollback_frames,'native',observe):
        t=time.perf_counter();out,m=catalogue('DEC-35',s);cost=time.perf_counter()-t
        arms['original']=dict(**counts(out,truth),seconds=cost)
    t=time.perf_counter();out,m=prefix(s);out,m=scan(s,out,m);base=time.perf_counter()-t
    actions=[('rate',rate),('paid',paid),('join',joined)];actions=actions[seed%3:]+actions[:seed%3]
    for k,fn in actions:
        t=time.perf_counter();z,meta=fn(s,out,m);cost=base+time.perf_counter()-t
        assert meta['complete'] and set(z)<=set(meta['bank'])
        arms[k]=dict(**counts(z,truth),seconds=cost)
    return dict(seed=seed,source=source,geometry_seconds=g,arms=arms)


if __name__=='__main__':
    out=OUT/'k50';out.mkdir(exist_ok=True)
    for seed in range(999001,999025):
        write(out/f'{seed}.json',run(seed));print(seed,flush=True)
