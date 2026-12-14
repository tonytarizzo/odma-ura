"""Complete matched screening cost for archived physical transfer searches."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np

from innovation_dual import CountBank
from innovation_exchange import all_pairs
from innovation_exchange_fast import select
from innovation_trial import OUT,hp,reconstruct,write


def trial(seed):
    s,_,meta,_,_=reconstruct(seed,'development');fit=Counter(dict(meta['cancellation_action']))
    m=s.model;b=CountBank(s,meta['bank']);r=s.y-b.matrix@b.vector(fit);v=s.noise_var+(s.k-fit.total())/m.n
    data={}
    for mode in (('screened','full') if seed%2 else ('full','screened')):
        t=time.perf_counter()
        if mode=='full':
            ids,table=all_pairs(m,r,b.atoms,fit,v);j,q=np.unravel_index(np.argmax(table),table.shape)
            triple=(ids[j],int(q),float(table[j,q]))
        else:triple,stats=select(m,r,b.atoms,fit,v)
        data[mode]=dict(result=triple,seconds=time.perf_counter()-t)
    x,y=data['screened']['result'],data['full']['result']
    assert x[:2]==y[:2] and abs(x[2]-y[2])<=1e-9
    return dict(seed=seed,**data,**stats)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','run','summarize']);a=p.parse_args()
    out=OUT/'exchange_cost';src=[Path(__file__),*(Path(__file__).with_name('innovation_exchange'+name) for name in ['.py','_fast.py','_cost.md'])]
    hashes={p.name:hp(p) for p in src};seeds=list(range(7101,7125))
    if a.task=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,seeds=seeds))
    elif a.task=='run':
        assert json.loads((out/'freeze.json').read_bytes())['sources']==hashes
        for seed in seeds:
            write(out/f'frame_{seed}.json',trial(seed));print(seed,flush=True)
    else:
        rows=[json.loads(p.read_bytes()) for p in sorted(out.glob('frame_*.json'))]
        vals={k:sum(r[k] for r in rows) for k in ('expensive','all_overlaps','pairs','surviving_pairs')}
        vals.update({k+'_seconds':sum(r[k]['seconds'] for r in rows) for k in ('full','screened')})
        print(json.dumps(dict(frames=len(rows),**vals)))
