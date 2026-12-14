"""Two-pass incidence accumulation for the frozen eight-fold estimator."""
from pathlib import Path
import json
import sys
import time
import tracemalloc

import numpy as np
from chip_trial import HeldChip, geometry, make_frame
from framework.polar_held_interference import HeldResourceMoments


def read_case(seed,dev):
    m,_ = geometry(seed)
    s,_ = make_frame(m,seed,0)
    saved = json.loads((dev/f'frame_{seed}.json').read_bytes())['arms']['held']
    result = []
    for round_index in (0,1):
        if round_index:
            for w in saved['native_accepted'][:saved['native_rounds'][0]]:
                p, x = m.symbols(w)
                s.y[m.positions[p]] -= x
        h = 100 - (saved['native_rounds'][0] if round_index else 0)
        args = m.positions,m.amplitudes,np.array(m.keys,dtype=object)==0,m.n,s.y,s.noise_var,h
        elapsed, peak, constructors = {}, {}, {}
        order = (('full',HeldChip),('streamed',HeldResourceMoments))
        if (seed+round_index)%2:
            order = order[::-1]
        for name,f in order:
            tic = time.perf_counter()
            constructors[name] = f(*args)
            elapsed[name] = time.perf_counter()-tic
        full, streamed = constructors['full'],constructors['streamed']
        for field in ('sums','energy','mean','pi'):
            np.testing.assert_array_equal(getattr(full,field),getattr(streamed,field))
        for p in range(m.p):
            np.testing.assert_array_equal(full.llr(p),streamed.llr(p))
        for name,f in order:
            tracemalloc.start()
            measured = f(*args)
            peak[name] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            del measured
        result.append(dict(seed=seed,round=round_index,h=h,patterns=m.p,elapsed=elapsed,peak=peak))
    return result


if __name__=='__main__':
    dev = Path(sys.argv[1])
    rows = [row for s in (7113,7114,7115) for row in read_case(s,dev)]
    peak = {k:max(r['peak'][k] for r in rows) for k in ('full','streamed')}
    elapsed = {k:sum(r['elapsed'][k] for r in rows) for k in peak}
    result = dict(rows=rows,peak=peak,elapsed=elapsed,gate=peak['streamed']<=.5*peak['full'])
    with (dev/'memory.json').open('x') as file:
        json.dump(result,file,indent=2)
    print(result)
