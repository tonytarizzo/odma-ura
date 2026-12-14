"""Rebuild the actual balanced receiver prefix and persist only the selected paid query contexts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_history import observed_receiver,ROOT
from legal_repair import BASE,SEEDS
from framework.polar_count_cavity import cavity_query
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry,make_frame


def receipt(seed,out,archived):
    tic=time.perf_counter()
    model,_=geometry(seed)
    setup=time.perf_counter()-tic
    tic=time.perf_counter()
    s,labels=make_frame(model,seed,0)
    snapshot=input_snapshot(s)
    source=time.perf_counter()-tic
    tic=time.perf_counter()
    action,meta,history=observed_receiver(s)
    prefix=time.perf_counter()-tic
    if archived:
        ref=json.loads((BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
        a=ref['arms']['count_growth']
        assert labels==ref['labels'] and snapshot==ref['input_snapshot'] and dict(a['action'])==action
        assert a['bank']==meta['bank'] and dict(a['cancellation_action'])==dict(meta['cancellation_action'])
        assert [(r['llr_sha256'],r['ids']) for r in a['meta']['queries']]==[(r['llr_sha256'],r['ids']) for r in meta['continuation']['queries']]
    fitted=Counter(dict(meta['cancellation_action']))
    row=dict(seed=seed,labels=labels,base=sorted(action.items()),bank=meta['bank'],fit=sorted(fitted.items()),prefix_seconds=prefix,
             geometry_seconds=setup,source_seconds=source,source=snapshot,history=history.metadata(),eligible=s.k-fitted.total()==1)
    if row['eligible']:
        tic=time.perf_counter()
        bank=CountBank(s,meta['bank'])
        raw=s.y-bank.matrix@bank.vector(fitted)
        p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
        llr,context=cavity_query(s,fitted,raw,p)
        row['terminal_setup_seconds']=time.perf_counter()-tic
        tic=time.perf_counter()
        old=history.latest(p,llr,context['variance'])
        row['history_access_seconds']=time.perf_counter()-tic
        row.update(pattern=p,variance=context['variance'],prior_stage=old.phase if old else None,prior_variance=old.variance if old else None,
                   llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),prior_llr_sha256=hashlib.sha256(old.llr.tobytes()).hexdigest() if old else None)
        if archived:
            q=json.loads((ROOT/'results/dec35_repair_study/legal/hull_scl'/f'frame_{seed}.json').read_bytes())
            assert row['llr_sha256']==q['query_sha256'] and p==q['pattern']
        np.savez(out/f'input_{seed}.npz',now=llr,old=old.llr if old else np.empty(0),amplitudes=model.amplitudes[p])
    with (out/f'frame_{seed}.json').open('x') as f:
        json.dump(row,f,allow_nan=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--part',type=int,required=True,choices=(0,1))
    args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        if (seed-SEEDS.start)%2==args.part:
            receipt(seed,out,True)
            print(seed,flush=True)

if __name__=='__main__':
    main()
