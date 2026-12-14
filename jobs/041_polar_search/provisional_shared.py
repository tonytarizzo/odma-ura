"""Run the unchanged rate study while retaining verifiable pre-magnitude count states."""

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import provisional_rate_fresh as fresh
from provisional_rate_trial import SEEDS,finite
from provisional_trial import count_growth,finish,geometry,hp,input_snapshot,make_frame


def save(path,data):
    tmp=path.with_suffix('.pending')
    with tmp.open('x') as f: json.dump(data,f)
    if path.exists():raise FileExistsError(path)
    os.rename(tmp,path)


def receipt(seed,base,meta,record):
    return dict(seed=seed,record_sha256=hp(record),action=sorted(base.items()),
                meta=dict(complete=meta['complete'],bank=meta['bank'],cancellation_action=meta['cancellation_action']))


def run(top):
    job=Path(__file__).parent
    paths=[job/p for p in ('provisional_rate_fresh.py','provisional.py','provisional_rate.py','provisional_rate_design.md',
        'provisional_rate_fresh.md','provisional_trial.py','provisional_rate_trial.py','provisional_rate_allocation.py')]
    hashes={p.name:hp(p) for p in paths}
    for panel in ('confirmation','replication'):
        seeds=SEEDS[panel]
        out=top/panel;out.mkdir(exist_ok=True,parents=True)
        receipts=out/'prefix_receipts';receipts.mkdir(exist_ok=True)
        snap=dict(finite=finite(),sources=hashes,seeds=list(seeds))
        if (out/'freeze.json').exists():assert json.loads((out/'freeze.json').read_bytes())==snap
        else:save(out/'freeze.json',snap)
        release=dict(source=hp(Path(__file__)),prior=hp(out/'freeze.json'),design=hp(job/'provisional_shared_design.md'))
        if (receipts/'freeze.json').exists():assert json.loads((receipts/'freeze.json').read_bytes())==release
        else:save(receipts/'freeze.json',release)
        for j,seed in enumerate(seeds):
            record=out/f'frame_{seed}.json'; side=receipts/record.name
            if record.exists() and side.exists():
                assert json.loads(side.read_bytes())['record_sha256']==hp(record)
                continue
            if record.exists():
                row=json.loads(record.read_bytes())
                m,_=geometry(seed);sc,labels=make_frame(m,seed,0)
                assert input_snapshot(sc)==row['input'] and labels==row['truth']
                tick=time.perf_counter()
                base,meta=count_growth(sc);inc,combined=finish(sc,base,meta,'magnitude')
                assert inc==dict(row['incumbent']['action']) and combined['bank']==row['incumbent_bank'] and meta['complete']
                data=receipt(seed,base,meta,record)
                data['reconstruction_seconds']=time.perf_counter()-tick
            else:
                captured=[]
                def observe(s):
                    pair=count_growth(s)
                    captured.append(pair)
                    return pair
                with patch.object(fresh,'count_growth',observe):row=fresh.cold(seed)
                assert len(captured)==1
                save(record,row)
                base,meta=captured[0]
                data=receipt(seed,base,meta,record)
            save(side,data)
            if (j+1)%8==0:print(panel,j+1,'physical frames and receipts complete',flush=True)
        assert hashes=={p.name:hp(p) for p in paths}
        results=fresh.audit(out,seeds)
        save(out/'summary.json',results)
        print(panel,'rate complete:',results['totals'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
