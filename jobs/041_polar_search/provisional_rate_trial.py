"""Development and disjoint panel tests for the absolute code-rate challenger."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from provisional_rate import attempt, count_growth, finish, rate_score
from provisional_trial import BASE, geometry, hp, input_snapshot, make_frame, measure

SEEDS=dict(development=range(7101,7229),disjoint=range(7501,7629),confirmation=range(971001,971129),replication=range(971129,971257))
ARMS=('gated','always','raw','weak')


def finite():
    rng=np.random.default_rng(410303)
    ntest=0
    for n in range(2,8):
        free=np.arange(n)!=0
        alternatives=np.array([[1,*sign] for sign in product((-1.,1.),repeat=n-1)])
        for i in range(6):
            amp=rng.uniform(.1,1.,n); v=rng.uniform(.12,1.5); z=rng.normal(size=n)
            payload=int(rng.integers(1,6)); copies=int(rng.integers(1,4)); centre=alternatives[rng.integers(len(alternatives))]*amp
            logs=(((z-centre)**2-(z-alternatives*amp)**2)/(2*v)).sum(axis=1)
            exact=math.log(copies*((1<<payload)-1))+logsumexp(logs)-math.log(len(logs))
            np.testing.assert_allclose(rate_score(z,centre,free,v,payload,copies),exact,atol=1e-11)
            z[0]+=100
            np.testing.assert_allclose(rate_score(z,centre,free,v,payload,copies),exact,atol=1e-11)
            ntest+=1
    return ntest


def case(seed,study):
    m,_=geometry(seed); sc,labels=make_frame(m,seed,0)
    truth=Counter(labels)
    if study in ('development','disjoint'):
        if study=='development':
            path=BASE/'count_growth/main'/f'frame_{seed}.json'
            b=json.loads(path.read_bytes())
            t=json.loads((BASE/'algebra/folded_terminal/main'/path.name).read_bytes())
            v=b['arms']['count_growth']; prior=dict(complete=v['meta']['complete'],cancellation_action=v['cancellation_action'],bank=v['bank'])
            original=v['action']
        else:
            path=BASE/'paper_position/terminal_local/main'/f'frame_{seed}.json'
            b=json.loads(path.read_bytes());t=b;prior=b['baseline'];original=b['baseline_action']
        assert input_snapshot(sc)==b['input_snapshot'] and labels==b['labels']
        mag=t['arms']['magnitude'] if t['eligible'] else None
        trace=mag['trace'] if mag else None
        incumbent=dict(mag['action'] if mag else original)
        meta=dict(complete=prior['complete'],bank=sorted(set(prior['bank']).union(trace['query_ids'] if mag else [])),
                  cancellation_action=trace['cancellation'] if mag else prior['cancellation_action'],terminal_query=trace)
        row=dict(archived_input=hp(path))
    else:
        t=time.perf_counter()
        baseline,prior=count_growth(sc)
        incumbent,meta=finish(sc,baseline,prior,'magnitude')
        row=dict(cold_prefix_seconds=time.perf_counter()-t)
    fit=Counter(dict(meta['cancellation_action']))
    row.update(seed=seed,pre_h=100-sum(x[1] for x in prior['cancellation_action']),h=100-fit.total(),excess=sorted((fit-truth).items()),
               incumbent=measure(incumbent,meta['bank'],truth))
    # All arms run independently, including gate scoring on every skipped case.
    for arm in ARMS[seed%4:]+ARMS[:seed%4]:
        out,extra=attempt(sc,incumbent,meta,prior,arm)
        row[arm]=dict(**measure(out,extra['bank'],truth),trace=extra)
    return row


def summary(rows):
    totals={a:{k:sum(r[a][k] for r in rows) for k in ('misses','false','floor')} for a in ('incumbent',*ARMS)}
    for a in ARMS:
        totals[a].update(issued=sum(r[a]['trace']['issued'] for r in rows),seconds=sum(r[a]['trace']['seconds'] for r in rows))
    comparisons={}
    for a in ('incumbent','raw','weak','always'):
        discord=[r[a]['misses']-r['gated']['misses'] for r in rows]
        f=totals['gated']['false']-totals[a]['false']
        comparisons[a]=dict(net=sum(discord),false_increase=f,better=sum(x>0 for x in discord),worse=sum(x<0 for x in discord),
                            leave_best=sum(discord)-max([0]+discord),same_actions=sum(r[a]['action']==r['gated']['action'] for r in rows),
                            passes=sum(x>0 for x in discord)>=2 and sum(discord)>max([0]+discord) and f<=0)
    cost=(comparisons['incumbent']['passes'] and comparisons['always']['same_actions']==len(rows) and
          totals['gated']['issued']<=.60*totals['always']['issued'] and totals['gated']['seconds']<=.75*totals['always']['seconds'])
    groups={}
    for key,pred in [('saturated',lambda r:r['pre_h']==0),('one',lambda r:r['pre_h']==1),('many',lambda r:r['pre_h']>1)]:
        group=[r for r in rows if pred(r)]
        scores=[r['gated']['trace']['G'] for r in group if r['gated']['trace']['G'] is not None]
        groups[key]=dict(frames=len(group),trigger=sum(r['gated']['trace']['trigger'] for r in group),
                         G_quantiles=np.quantile(scores,[0,.25,.5,.75,1]).tolist() if scores else [],
                         excess_frames=sum(bool(r['excess']) for r in group),misses={a:sum(r[a]['misses'] for r in group) for a in totals})
    return dict(frames=len(rows),totals=totals,groups=groups,vs=comparisons,cost_gate=cost,
                accuracy_gate=comparisons['incumbent']['passes'] and comparisons['raw']['passes'],specific=comparisons['weak']['passes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',choices=SEEDS,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();tested=finite()
    args.out.mkdir(exist_ok=False,parents=True)
    paths=[Path(__file__),*(Path(__file__).with_name(f) for f in ('provisional_rate.py','provisional_rate_design.md','provisional.py','provisional_trial.py'))]
    hashes={p.name:hp(p) for p in paths}
    (args.out/'freeze.json').write_text(json.dumps(dict(sources=hashes,finite=tested,study=args.study),indent=2))
    rows=[]
    for seed in SEEDS[args.study]:
        r=case(seed,args.study);rows.append(r)
        (args.out/f'frame_{seed}.json').write_text(json.dumps(r))
        if len(rows)%16==0:print(len(rows),'complete',flush=True)
    assert hashes=={p.name:hp(p) for p in paths}
    result=summary(rows);(args.out/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
