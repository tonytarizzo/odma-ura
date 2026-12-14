"""Paired complete action comparison for two wide queries and their allocation."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np

from provisional_allocate import RULES, choose, destination, prefix, run, second
from provisional_rate_trial import SEEDS, finite as rate_finite
from provisional_trial import BASE, count_growth, finish, geometry, hp, input_snapshot, make_frame, measure


def finite():
    tests=rate_finite()
    for h0,h in ((1,0),(1,1),(2,1),(2,2),(3,0)):
        assert (destination('original_one',h0,h)=='occupied')==(h0==1)
        assert (destination('updated_empty',h0,h)=='occupied')==(h==0)
    # Enumerate the two signs exactly under each single-slot folded Gaussian placement.
    y=np.array([.4,.7,.1]); amps=np.array([[.5,0,.6],[0,.7,.1]])
    variance=.3
    score=(np.logaddexp(amps*y/variance,-amps*y/variance)-np.log(2.)-amps**2/(2*variance)).sum(axis=1)
    densities=np.prod((np.exp(-.5*(y-amps)**2/variance)+np.exp(-.5*(y+amps)**2/variance))/2.,axis=1)
    np.testing.assert_allclose(np.exp(score-score.max())/np.exp(score-score.max()).sum(),densities/densities.sum())
    return dict(rate=tests,h_checks=5,folded=1)


def original(seed,study):
    tick=time.perf_counter(); model,_=geometry(seed); geo=time.perf_counter()-tick
    sc,labels=make_frame(model,seed,0);truth=Counter(labels)
    if study in ('development','disjoint'):
        if study=='development':
            bp=BASE/'count_growth/main'/f'frame_{seed}.json'
            b=json.loads(bp.read_bytes());a=b['arms']['count_growth']
            meta=dict(complete=a['meta']['complete'],bank=a['bank'],cancellation_action=a['cancellation_action'])
            t=json.loads((BASE/'algebra/folded_terminal/main'/bp.name).read_bytes())
            base=dict(a['action'])
        else:
            bp=BASE/'paper_position/terminal_local/main'/f'frame_{seed}.json'
            b=json.loads(bp.read_bytes());t=b;meta=b['baseline'];base=dict(b['baseline_action'])
        assert b['labels']==labels and input_snapshot(sc)==b['input_snapshot']
        trace=t['arms']['magnitude'] if t['eligible'] else None
        inc=measure(dict(trace['action']) if trace else base,set(meta['bank']).union(trace['trace']['query_ids'] if trace else []),truth)
        costs=dict(previous_source=hp(bp),geometry=geo)
        if study=='disjoint':costs.update(base_seconds=b['base_seconds'],geometry=b['geometry_seconds'],incumbent_extra=b['finish_seconds']['magnitude'])
    else:
        tick=time.perf_counter();base,meta=count_growth(sc);bc=time.perf_counter()-tick
        tick=time.perf_counter();counts,m=finish(sc,base,meta,'magnitude');mc=time.perf_counter()-tick
        costs=dict(geometry=geo,base_seconds=bc,incumbent_extra=mc)
        inc=measure(counts,m['bank'],truth)
    return sc,truth,meta,base,inc,costs


def case(seed,study,archive):
    sc,truth,meta,base,inc,costs=original(seed,study)
    h=sc.k-sum(c for w,c in meta['cancellation_action'])
    row=dict(seed=seed,h=h,incumbent=inc,costs=costs,truth=sorted(truth.items()),input=input_snapshot(sc),arms={},selection={})
    if h==0 or not meta['cancellation_action']:
        for rule in RULES:
            row['arms'][rule]=dict(**measure(base,meta['bank'],truth),seconds=0.,calls=0,mode=None)
        return row
    ctx=prefix(sc,meta)
    selected={}
    for rule in RULES:
        mode,extra=choose(sc,ctx,rule)
        row['selection'][rule]=extra
        selected[rule]=mode
    outcomes={}
    for mode in (('raw','occupied') if seed%2 else ('occupied','raw')):
        out,trace=second(sc,ctx,mode)
        outcomes[mode]=measure(out,trace['bank'],truth),trace
    row.update(first=ctx['first'],first_seconds=ctx['seconds'],updated_h=sc.k-ctx['counts'].total(),
               intermediate=sorted(ctx['counts'].items()),seconds={mode:t['seconds'] for mode,(_,t) in outcomes.items()},
               second={mode:t['query'] for mode,(_,t) in outcomes.items()})
    for rule,mode in selected.items():
        metrics,trace=outcomes[mode]
        row['arms'][rule]=dict(**metrics,mode=mode,calls=2,
                              seconds=ctx['seconds']+row['selection'][rule]['selection_seconds']+trace['seconds'])
    if study=='development':
        other=json.loads((archive/f'frame_{seed}.json').read_bytes())
        for m,previous in [('raw','raw'),('occupied','conventional')]:
            t=other[previous]['trace']
            expected=other[previous]['action']
            assert dict(row['arms'][m]['action'])==dict(expected) and dict(t['intermediate'])==dict(row['intermediate'])
            assert ctx['first']['llr_sha256']==t['queries'][0]['llr_sha256'] and ctx['first']['ids']==t['queries'][0]['ids']
            assert all(row['second'][m][k]==t['queries'][1][k] for k in ('llr_sha256','ids','pattern'))
    return row


def sums(rows):
    arms=('incumbent',*RULES)
    scores={a:[r['incumbent'] if a=='incumbent' else r['arms'][a] for r in rows] for a in arms}
    totals={a:{k:sum(s[k] for s in rs) for k in ('misses','false','floor')} for a,rs in scores.items()}
    for a in RULES:
        totals[a].update(calls=sum(x['calls'] for x in scores[a]),extra_seconds=sum(x['seconds'] for x in scores[a]),
                         occupied=sum(x['mode']=='occupied' for x in scores[a]))
    pairs={}
    for b in ('original_one','updated_empty','evidence','raw'):
        for a in ('incumbent','raw','occupied','original_one','updated_empty'):
            if a==b:continue
            d=[x['misses']-y['misses'] for x,y in zip(scores[a],scores[b])]
            f=totals[b]['false']-totals[a]['false']
            pairs[a+'_'+b]=dict(saved=sum(d),better=sum(i>0 for i in d),worse=sum(i<0 for i in d),leave_best=sum(d)-max([0]+d),
                                 worst=-min([0]+d),extra_false=f,passes=sum(i>0 for i in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
    base_time=sum(r['costs']['geometry']+r['costs']['base_seconds'] for r in rows) if 'base_seconds' in rows[0]['costs'] else 0.
    gates={b:(all(pairs[a+'_'+b]['passes'] for a in ('incumbent','raw','occupied'))
             and base_time+totals[b]['extra_seconds']<2*(base_time+totals['occupied']['extra_seconds'])) for b in RULES[2:]}
    simple=next((b for b in RULES[2:4] if gates[b]),None)
    evidence=gates['evidence'] and (simple is None or (pairs[simple+'_evidence']['better']>=2 and pairs[simple+'_evidence']['saved']>=2))
    return dict(frames=len(rows),totals=totals,pairs=pairs,common_seconds=base_time,gates=gates,
                advance=([simple] if simple else [])+(['evidence'] if evidence else []))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',choices=SEEDS,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--archive',type=Path,default=BASE.parents[0]/'dec35_search_study/provisional/development')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),*(Path(__file__).with_name(f) for f in ('provisional_allocate.py','provisional_allocate_design.md',
                      'provisional_rate.py','provisional.py','provisional_trial.py','provisional_rate_trial.py'))]
    hashes={p.name:hp(p) for p in sources}
    (args.out/'freeze.json').write_text(json.dumps(dict(finite=finite(),sources=hashes,seeds=list(SEEDS[args.study])),indent=2))
    rows=[]
    for seed in SEEDS[args.study]:
        r=case(seed,args.study,args.archive);rows.append(r)
        (args.out/f'frame_{seed}.json').write_text(json.dumps(r))
        if len(rows)%16==0:print(len(rows),'complete',flush=True)
    assert hashes=={p.name:hp(p) for p in sources}
    result=sums(rows);(args.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
