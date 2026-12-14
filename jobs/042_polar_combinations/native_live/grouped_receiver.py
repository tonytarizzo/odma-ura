"""Paired whole-receiver timing only after the fold-histogram inference gate."""
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,digest,frame,read,write
from grouped import GroupedMoments,group_update
import framework.polar_conditional_serial as receiver


def main():
    root=ROOT/'results/dec42_study/native'
    if not read(root/'grouped_first/summary.json')['passed']:
        print('Inference gate stopped this receiver trial',flush=True);return
    out=root/'grouped_receiver';out.mkdir(exist_ok=False)
    files=[Path(__file__),HERE/'grouped.py',HERE/'grouped_design.md',ROOT/'framework/polar_conditional_serial.py']
    write(out/'freeze.json',dict(seeds=[7113,7128],db=.25,sources={p.name:digest(p) for p in files}));rows=[]
    for seed in range(7113,7129):
        s,truth,g=frame(seed,.25);prior=read(root/f'waterfall/combined_{seed}.json');assert prior['labels']==truth
        assert hashlib.sha256(s.y.tobytes()).hexdigest()==prior['y'];row={};data={}
        for k in (('old','grouped') if seed%2 else ('grouped','old')):
            start=time.perf_counter();cpu=time.process_time()
            if k=='old':o,m=receiver.run(s)
            else:
                with patch.object(receiver,'SerialMoments',GroupedMoments),patch.object(receiver,'update',group_update):o,m=receiver.run(s)
            elapsed=time.perf_counter()-start;cp=time.process_time()-cpu
            assert o==dict(prior['raw']['action']) and sorted(m['native_accepted'])==[w for w,c in prior['native']['action']]
            data[k]=(o,m['bank'],m['cancellation_action'],m['native_accepted'],m['native']['rounds'],m['native']['valid_ids'],
                     m['native']['calls'],m['native']['residual_sha256'],m['continuation']['actual_scl_calls'])
            row[k]=dict(seconds=elapsed+g,receiver_cpu=cp,geometry=g,native_seconds=m['native']['seconds'],calls=m['native']['calls'])
        assert data['old']==data['grouped'];rows.append(row);write(out/f'frame_{seed}.json',dict(seed=seed,arms=row));print(seed,flush=True)
    sums={k:{v:sum(r[k][v] for r in rows) for v in rows[0][k]} for k in ('old','grouped')}
    ratio=sums['grouped']['seconds']/sums['old']['seconds'];median=float(np.median([r['grouped']['seconds']/r['old']['seconds'] for r in rows]))
    answer=dict(totals=sums,ratio=ratio,median_ratio=median,passed=ratio<=.95 and median<=.95)
    write(out/'summary.json',answer);print(answer,flush=True)


if __name__=='__main__':main()
