"""Common first-round inputs and rotated, complete demapper timing."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from chip_trial import HeldChip, RepetitionPolarCode, geometry, make_frame, run
from mixture import candidates, demap, finite


def mixture(s, ranking):
    started = time.perf_counter()
    m = s.model
    est = HeldChip(m.positions,m.amplitudes,np.array(m.keys,dtype=object)==0,m.n,s.y,s.noise_var,s.k)
    best = candidates(est)
    code = RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
    setup = time.perf_counter()-started
    started = time.perf_counter()
    calls = []
    for p in ranking:
        words,_ = code.decode_list(demap(est,best,p))
        calls.append([m.word(p,w) for w in words])
    return dict(calls=calls,setup=setup,search=time.perf_counter()-started)


def main(out):
    out.mkdir(exist_ok=False)
    checks = finite()
    rows = []
    arms = ('original','wide','held','mixture')
    for n,seed in enumerate(range(7101,7113)):
        m,_ = geometry(seed)
        s, labels = make_frame(m,seed,0)
        reference = json.loads((out.parent/'chip'/f'frame_{seed}.json').read_bytes())
        truth = set(labels)
        ranking = np.array(reference['patterns'])
        row = {}
        for key in arms[n%4:]+arms[:n%4]:
            data = mixture(s,ranking) if key=='mixture' else run(s,ranking,key)
            if key != 'mixture':
                assert data['calls'] == reference['data'][key]['calls']
            words = {v[0] for v in data['calls'] if v}
            row[key] = dict(correct=len(words&truth),false=len(words-truth),seconds=data['setup']+data['search'],setup=data['setup'])
        rows.append(row)
        (out/f'frame_{seed}.json').write_text(json.dumps(row,indent=2))
    totals = {k:sum((Counter(r[k]) for r in rows),Counter()) for k in arms}
    delta = [r['mixture']['correct']-r['held']['correct'] for r in rows]
    gate = (sum(delta)>=8 and sum(d>0 for d in delta)>=4 and sum(delta)>max(delta)
            and totals['mixture']['false']<=totals['held']['false']+4 and totals['mixture']['seconds']<=2*totals['original']['seconds'])
    result = dict(finite=checks,totals=totals,delta=delta,gate=gate)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
