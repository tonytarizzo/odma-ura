"""Check the callable local-dual finish against exact saved input bytes and emitted complete words."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from innovation_finish import finish
from innovation_trial import OUT,reconstruct,measure


def verify(panel):
    paths=sorted((OUT/panel).glob('frame_*.json'))
    rows=[json.loads(path.read_bytes()) for path in paths]
    chosen=[next(r for r in rows if r['h'] and 'dual_gate' in r['chosen']),
            next(r for r in rows[::-1] if not r['h'] and 'dual_gate' not in r['chosen'])]
    modes=['magnitude','folded','raw_dual','rate','occ_dual','weak','rate_gate','dual_gate']
    for r in chosen:
        s,truth,meta,base,_=reconstruct(r['seed'],panel)
        for mode in modes:
            out,extra=finish(s,base,meta,policy=mode)
            want=r['arms'][mode];got=measure(out,extra['bank'],truth)
            assert all(got[k]==want[k] for k in ['misses','false','floor'])
            assert extra['issued']==(mode in r['chosen'])
            if extra['issued']:
                q=tuple(r['chosen'][mode]);old=r['distinct'][str(q)]
                assert (extra['pattern'],extra['word'])==q and extra['ids']==old['ids'] and extra['llr_sha256']==old['llr']
    return dict(cases=[r['seed'] for r in chosen],complete_arm_inputs=len(modes)*len(chosen))


def verify_join(panel):
    rows=[json.loads(p.read_bytes()) for p in sorted((OUT/f'join_{panel}').glob('frame_*.json'))]
    cases=[next(r for r in rows if 'join_gate' in r['chosen']),next(r for r in rows[::-1] if 'join_gate' not in r['chosen'])]
    for r in cases:
        read=json.loads((OUT/panel/f"frame_{r['seed']}.json").read_bytes())
        s,truth,meta,base,_=reconstruct(r['seed'],panel)
        for mode in ('repeat','join','repeat_gate','join_gate'):
            out,extra=finish(s,base,meta,policy=mode);got=measure(out,extra['bank'],truth)
            assert all(got[k]==r['arms'][mode][k] for k in ('misses','false','floor')) and extra['issued']==(mode in r['chosen'])
            if extra['issued']:
                q=str(tuple(r['chosen'][mode]))
                call=r['calls'][q] if q in r['calls'] else read['distinct'][q]
                assert call['ids']==extra['ids'] and call['llr']==extra['llr_sha256']
    return dict(cases=[r['seed'] for r in cases],verified=8)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('--join',action='store_true')
    a=p.parse_args();print(json.dumps((verify_join if a.join else verify)(a.panel)))
