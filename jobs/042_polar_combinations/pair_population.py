"""Unknown-placement, two-user collision and distinct-location matched population diagnostic."""
from collections import Counter
import time
import numpy as np

from frames import OUT,catalogue,counts,frame,write
from baselines.polar import PolarCode
from framework.polar_tractable import PolarScenario,integer
from framework.polar_count_growth import run as growth
from framework.polar_terminal_scan import finish as scan
from pair_members import discover,finish


def run(seed):
    reference,_,g=frame(seed);m=reference.model
    rng=np.random.default_rng([741228,seed]);p,q=map(int,rng.choice(m.p,2,replace=False))
    u=[integer(v) for v in rng.integers(2,size=(2,m.b),dtype=np.uint8)]
    noise=rng.normal(0,np.sqrt(reference.noise_var),m.n)
    rows={}
    for name,second in (('same',p),('distinct',q)):
        truth=[(p<<m.b)|u[0],(second<<m.b)|u[1]];y=noise.copy()
        for w in truth:
            t,x=m.symbols(w);y[m.positions[t]]+=x
        s=PolarScenario(m,y,2,reference.noise_var);arms={}
        start=time.perf_counter();o,meta=catalogue('DEC-35',s);arms['original']=dict(**counts(o,truth),seconds=time.perf_counter()-start)
        start=time.perf_counter();base,meta=growth(s);base,meta=scan(s,base,meta);cost=time.perf_counter()-start
        arms['scan']=dict(**counts(base,truth),seconds=cost)
        start=time.perf_counter();state=discover(s,meta);out,ext=finish(s,base,meta,state,'mutual')
        arms['scan_pair']=dict(**counts(out,truth),seconds=cost+time.perf_counter()-start,calls=ext['pair_member']['calls'])
        empty=dict(cancellation_action=[],bank=[],complete=True);start=time.perf_counter()
        state=discover(s,empty);out,ext=finish(s,{},empty,state,'mutual');t=time.perf_counter()-start
        arms['from_empty']=dict(**counts(out,truth),seconds=t,calls=ext['pair_member']['calls'],p=state['p'])
        arms['forced_pair']=counts(dict(Counter(state['pairs'][0])),truth)
        # Supplied first user's exact waveform and companion placement. Costs diagnostic only.
        _,x=m.symbols(truth[0]);res=y.copy();res[m.positions[p]]-=x
        code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
        words,_=code.decode_list(2*m.amplitudes[second]*res[m.positions[second]]/s.noise_var)
        oracle=truth[1] in [m.word(second,b) for b in words]
        rows[name]=dict(arms=arms,detected_first=state['p']==p,oracle_partner=oracle)
    return dict(seed=seed,geometry_seconds=g,rows=rows)


if __name__=='__main__':
    out=OUT/'pair_population';out.mkdir(exist_ok=True)
    for seed in range(996001,996041):
        write(out/f'{seed}.json',run(seed));print(seed,flush=True)
