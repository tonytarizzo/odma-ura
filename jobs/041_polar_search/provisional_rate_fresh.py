"""Cold physical panels with a shared registered prefix, audited outcomes and whole receiver replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import binomtest

from provisional_rate import attempt,run
from provisional_rate_allocation import main as allocation
from provisional_rate_trial import ARMS,SEEDS,finite,summary
from provisional_trial import count_growth,finish,geometry,hp,input_snapshot,make_frame,measure


def cold(seed):
    tick=time.perf_counter(); m,_=geometry(seed); gs=time.perf_counter()-tick
    sc,labels=make_frame(m,seed,0)
    truth=Counter(labels); snap=input_snapshot(sc)
    tick=time.perf_counter();base,prior=count_growth(sc); bt=time.perf_counter()-tick
    tick=time.perf_counter();inc,meta=finish(sc,base,prior,'magnitude'); mt=time.perf_counter()-tick
    f=Counter(dict(meta['cancellation_action']))
    row=dict(seed=seed,pre_h=100-sum(c for _,c in prior['cancellation_action']),h=100-f.total(),excess=sorted((f-truth).items()),
             geometry_seconds=gs,base_seconds=bt,magnitude_seconds=mt,truth=labels,input=snap,
             incumbent=measure(inc,meta['bank'],truth),incumbent_bank=meta['bank'],complete=meta['complete'])
    for arm in ARMS[seed%4:]+ARMS[:seed%4]:
        tick=time.perf_counter();out,q=attempt(sc,inc,meta,prior,arm);wall=time.perf_counter()-tick
        row[arm]=dict(**measure(out,q['bank'],truth),trace=q,wall_seconds=wall)
    assert snap==input_snapshot(sc) and row['complete']
    return row


def audit(out,seeds):
    rows=[json.loads((out/f'frame_{s}.json').read_bytes()) for s in seeds]
    assert len(set(r['input']['arrays']['y'] for r in rows))==len(rows)
    for seed,r in zip(seeds,rows):
        assert r['seed']==seed and r['complete']
        truth=Counter(r['truth'])
        for arm in ('incumbent',*ARMS):
            m=r[arm]; pairs=m['action']; action=Counter(dict(pairs));bank=set(r['incumbent_bank'] if arm=='incumbent' else m['trace']['bank'])
            assert len(pairs)==len(action) and set(action)<=bank and action.total()<=100
            assert all(type(w) is int and 0<=w<2**100 and type(c) is int and c>0 for w,c in pairs)
            agree=sum(min(n,action[w]) for w,n in truth.items())
            assert m['matched']==agree and 100-agree==m['misses'] and (action-truth).total()==m['false']
            assert m['floor']==sum(n for w,n in truth.items() if w not in bank)
            if arm in ARMS:assert r['gated']['trace']['trigger']==r[arm]['trace']['trigger']
        gated=r['gated']['trace']['issued']
        assert r['gated']['action']==r['always' if gated else 'incumbent']['action']
    eligible=[r['seed'] for r in rows if r['gated']['trace']['issued']]
    inactive=[r['seed'] for r in rows if not r['gated']['trace']['issued']]
    verify=sorted(set(eligible[:1]+eligible[-1:]+inactive[:1]))
    for seed in verify:
        r=rows[seed-seeds[0]]
        m,_=geometry(seed);sc,labels=make_frame(m,seed,0)
        assert labels==r['truth'] and r['input']==input_snapshot(sc)
        out_,meta=run(sc); q=meta['challenge'];stored=r['gated']['trace']
        assert dict(r['gated']['action'])==out_ and meta['complete']
        for field in ('G','trigger','issued','bank','selected','target','pattern','ids','list_metrics','fit'):
            assert q.get(field)==stored.get(field),field
    result=summary(rows)
    common=sum(r['geometry_seconds']+r['base_seconds']+r['magnitude_seconds'] for r in rows)
    charged={a:common+sum(r[a]['wall_seconds'] for r in rows) for a in ARMS}
    rng=np.random.default_rng([410971,seeds[0]])
    inference={}
    for a in ('incumbent','raw','weak','always'):
        d=np.asarray([r[a]['misses']-r['gated']['misses'] for r in rows])
        boot=rng.choice(d,(20000,len(rows)),replace=True).mean(axis=1)/100
        wins=int((d>0).sum());losses=int((d<0).sum())
        inference[a]=dict(gain_pupe_95=np.quantile(boot,[.025,.975]).tolist(),wins=wins,losses=losses,
                          paired_sign_p=binomtest(wins,wins+losses,.5,alternative='greater').pvalue if wins+losses else 1.)
    result.update(common_seconds=common,geometry_seconds=sum(r['geometry_seconds'] for r in rows),charged_seconds=charged,
                  timing_gate=charged['gated']<=2*charged['raw'],replays=verify,random_allocation=allocation(out),inference=inference)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--panels',nargs='+',choices=('confirmation','replication'),
        default=['confirmation','replication'])
    args=parser.parse_args()
    sources=[Path(__file__),*(Path(__file__).with_name(f) for f in ('provisional.py','provisional_rate.py','provisional_rate_design.md',
        'provisional_rate_fresh.md','provisional_trial.py','provisional_rate_trial.py','provisional_rate_allocation.py'))]
    hashes={p.name:hp(p) for p in sources}
    for name in args.panels:
        out=args.out/name;out.mkdir(parents=True,exist_ok=False)
        seeds=SEEDS[name]
        (out/'freeze.json').write_text(json.dumps(dict(finite=finite(),sources=hashes,seeds=list(seeds)),indent=2))
        for i,seed in enumerate(seeds):
            r=cold(seed); (out/f'frame_{seed}.json').write_text(json.dumps(r))
            if (i+1)%8==0:print(name,i+1,'complete',flush=True)
        assert hashes=={p.name:hp(p) for p in sources}
        res=audit(out,seeds);(out/'summary.json').write_text(json.dumps(res,indent=2))
        print(name,'verified',res['totals'],flush=True)
