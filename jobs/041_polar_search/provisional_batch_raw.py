"""Compute-charged batch allocation of raw searches using folded placement probabilities."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from provisional import CountBank,logcosh
from provisional_paid_controls import read
from provisional_rate_allocation import ways
from provisional_trial import BASE,geometry,hp,input_snapshot,make_frame


def rank(root,name):
    out=root/('paid_'+name);frozen=read(out/'summary.json')
    rows=[];scan=0.
    for path in sorted(out.glob('frame_*.json')):
        row=read(path);seed=row['seed'];h=row['h'];prob=0.
        if h>0 and row['raw']['issued']:
            if name=='development':
                b=read(BASE/'count_growth/main'/path.name);source=b['arms']['count_growth']
                t=read(BASE/'algebra/folded_terminal/main'/path.name)
            else:
                b=read(BASE/'paper_position/terminal_local/main'/path.name);source=b['baseline'];t=b
            mag=t['arms']['magnitude']['trace'] if t['eligible'] else None
            ids=set(source['bank']).union(mag['query_ids'] if mag else [])
            a=Counter(dict(mag['cancellation'] if mag else source['cancellation_action']))
            assert a.total()==100-h
            m,_=geometry(seed);sc,labels=make_frame(m,seed,0)
            assert labels==b['labels'] and input_snapshot(sc)==b['input_snapshot']
            tick=time.perf_counter()
            bank=CountBank(sc,ids);r=sc.y-bank.matrix@bank.vector(a)
            magscore=np.abs(r[m.positions]).sum(axis=1)
            if mag and a==Counter(dict(source['cancellation_action'])):magscore[mag['pattern']]=-np.inf
            q=int(np.argmax(magscore));assert q==row['raw']['trace']['pattern']
            v=sc.noise_var+(h-1)/m.n
            beta=np.empty(m.p)
            for i in range(0,m.p,128):
                j=min(i+128,m.p);amp=m.amplitudes[i:j]
                beta[i:j]=(logcosh(amp*r[m.positions[i:j]]/v)-amp**2/(2*v)).sum(axis=1)
            pi=math.exp(float(beta[q]-logsumexp(beta)))
            prob=1. if pi>=1 else -math.expm1(h*math.log1p(-pi))
            scan+=time.perf_counter()-tick
        rows.append(dict(seed=seed,h=h,prob=prob,issued=row['raw']['issued'],gated=row['trigger'],
                         inc=row['incumbent'],raw=row['raw'],signed=row['gated']))
    m=sum(r['gated'] for r in rows); pool=[r for r in rows if r['issued']]
    selected={r['seed'] for r in sorted(pool,key=lambda x:(-x['prob'],x['seed']))[:m]}
    metrics={}
    for key in ('misses','false'):
        base=sum(r['inc'][key] for r in rows)
        raw=sum((r['raw'] if r['seed'] in selected else r['inc'])[key] for r in rows)
        gated=sum(r['signed'][key] for r in rows)
        rand=m*sum(r['inc'][key]-r['raw'][key] for r in pool)/len(pool)
        metrics[key]=dict(incumbent=base,folded_batch_raw=raw,online_gated_signed=gated,uniform_raw_expected=base-rand)
    result=dict(frames=len(rows),extra_calls=m,raw_selected=sorted(selected),
                gated_overlap=sum(r['gated'] and r['seed'] in selected for r in rows),metrics=metrics,
                observed_ranking_seconds=scan,selected_raw_search_seconds=sum(r['raw']['trace']['seconds'] for r in rows if r['seed'] in selected),
                score=[[r['seed'],r['prob']] for r in rows],source_sha256=hp(Path(__file__)))
    with (out/'batch_raw.json').open('x') as f:json.dump(result,f,indent=2)
    print(name,{k:v for k,v in result.items() if k not in ('score','raw_selected')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('panel',choices=('development','disjoint'))
    args=p.parse_args();rank(args.root,args.panel)
