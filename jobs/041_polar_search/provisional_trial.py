"""Prospective panels and archived common-prefix development for a provisional polar pair."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

from provisional import MODES, ROOT, CountBank, PolarCode, count_growth, ratios, search
sys.path.insert(0,str(ROOT/'jobs/037_polar_tractable'))
from diagnose_native_rate_zero import input_snapshot
from framework.polar_terminal_query import finish
from framework.polar_tractable import PolarModel, PolarScenario
from rollback_frames import geometry, make_frame

BASE=ROOT/'results/polar_dec35_exploration_2026-11-11'
STUDIES=dict(development=range(7101,7229),confirmation=range(971001,971129),replication=range(971129,971257))


def finite():
    rng=np.random.default_rng(417000)
    for _ in range(64):
        n=6
        z=rng.normal(size=n)
        b=rng.uniform(.1,1,n); a=rng.uniform(.1,1,n); a[1]=0
        fixed=np.arange(n)==0; v=rng.uniform(.1,2)
        plus,minus=ratios(z,b,v,a,fixed)
        for j in range(n):
            signs=np.array([1.]) if fixed[j] else np.array([-1.,1.])
            def f(t):return logsumexp(-(t-signs*a[j])**2/(2*v))-math.log(len(signs))
            np.testing.assert_allclose([plus[j],minus[j]],[f(z[j]-b[j])-f(z[j]),f(z[j]+b[j])-f(z[j])],atol=1e-12)
    model=PolarModel(PolarCode(2,8,4),np.array([np.arange(8),np.arange(1,9)]),
                     np.sqrt(np.array([[.22,.08,.13,.12,.1,.11,.15,.09],[.18,.13,.10,.09,.12,.07,.14,.17]])),9)
    def atom(w):return model.waveform(w)
    checks=0; witness=None
    for _ in range(160):
        w,u,v=map(int,rng.integers(8,size=3))
        if w==u: continue
        y=atom(u)+atom(v)+rng.normal(0,.5,9)
        r=y-atom(w)
        np.testing.assert_allclose(r+atom(w)-atom(v),y-atom(v),atol=2e-16)
        s=PolarScenario(model,y,2,.25)
        bank=CountBank(s,{w,u,v})
        base=Counter([w]); intermediate=Counter([w,v]); pair=Counter([u,v])
        obj=lambda action:bank.objective(bank.vector(action))
        exact=lambda action:-np.linalg.norm(y-sum(c*atom(word) for word,c in action.items()))**2/.5-sum(math.lgamma(c+1) for c in action.values())
        np.testing.assert_allclose(obj(pair)-obj(intermediate),exact(pair)-exact(intermediate),atol=1e-12)
        if obj(intermediate)<obj(base)<obj(pair):
            witness=dict(w=w,u=u,v=v,addition=obj(intermediate)-obj(base),pair=obj(pair)-obj(base))
        checks+=1
    assert witness is not None
    return dict(mixture_cases=64,legal_count_fixtures=checks,deferred_witness=witness)


def hp(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(counts,bank,truth):
    c=Counter(counts)
    return dict(misses=(truth-c).total(),false=(c-truth).total(),matched=(c&truth).total(),
                floor=sum(n for w,n in truth.items() if w not in bank),action=sorted(c.items()))


def case(seed,study):
    if study=='development':
        bp=BASE/'count_growth/main'/f'frame_{seed}.json'
        tp=BASE/'algebra/folded_terminal/main'/bp.name
        saved,t=(json.loads(x.read_bytes()) for x in (bp,tp))
        a=saved['arms']['count_growth']
        baseline=dict(a['action'])
        meta=dict(complete=a['meta']['complete'],bank=a['bank'],cancellation_action=a['cancellation_action'])
        orig=Counter(saved['labels'])
        if t['eligible']:
            mag=t['arms']['magnitude']
            incumbent=measure(dict(mag['action']),set(meta['bank']).union(mag['trace']['query_ids']),orig)
        else: incumbent=measure(baseline,meta['bank'],orig)
        row=dict(incumbent=incumbent,source=[hp(bp),hp(tp)],historical_prefix_incomplete=True)
        fit=Counter(dict(meta['cancellation_action']))
        if fit and fit.total()<100:
            model,_=geometry(seed)
            s,labels=make_frame(model,seed,0)
            assert labels==saved['labels'] and input_snapshot(s)==saved['input_snapshot']
    else:
        t0=time.perf_counter()
        model,_=geometry(seed); setup=time.perf_counter()-t0
        s,labels=make_frame(model,seed,0); orig=Counter(labels)
        t0=time.perf_counter()
        baseline,meta=count_growth(s)
        prefix=time.perf_counter()-t0
        t0=time.perf_counter()
        out,mag=finish(s,baseline,meta,'magnitude')
        row=dict(incumbent=measure(out,mag['bank'],orig),geometry=setup,base_seconds=prefix,
                 incumbent_extra=time.perf_counter()-t0,source=input_snapshot(s),historical_prefix_incomplete=False)
        fit=Counter(dict(meta['cancellation_action']))
    row.update(seed=seed,h=100-fit.total(),base=measure(baseline,meta['bank'],orig),truth=sorted(orig.items()),fit=sorted(fit.items()))
    for mode in MODES[seed%4:]+MODES[:seed%4]:
        if row['h'] and fit:
            out,trace=search(s,baseline,meta,mode)
            assert len(trace['queries'])==2 and sum(out.values())<=100
            result=measure(out,trace['bank'],orig)
        else:
            trace=dict(eligible=False,queries=[],seconds=0.)
            result=row['base']
        row[mode]=dict(**result,trace=trace)
    return row


def aggregate(rows):
    results={}
    allarms=('incumbent',*MODES)
    for arm in allarms:
        results[arm]={k:sum(r[arm][k] for r in rows) for k in ('misses','false','floor')}
        if arm!='incumbent':
            results[arm]['queries']=sum(len(r[arm]['trace']['queries']) for r in rows)
            results[arm]['seconds']=sum(r[arm]['trace']['seconds'] for r in rows)
    pairs={}
    for b in ('provisional','immediate'):
        for a in ('incumbent','raw','conventional','immediate'):
            if a==b:continue
            d=[r[a]['misses']-r[b]['misses'] for r in rows]
            f=results[b]['false']-results[a]['false']
            pairs[a+'_'+b]=dict(saved=sum(d),false_increase=f,better=sum(v>0 for v in d),worse=sum(v<0 for v in d),
                                 leave_best=sum(d)-max([0]+d),maximum_regression=-min([0]+d),
                                 passes=sum(v>0 for v in d)>=2 and sum(d)>max([0]+d) and f<=sum(d) and min(d)>=-2)
    common=0 if rows[0]['historical_prefix_incomplete'] else sum(r['geometry']+r['base_seconds'] for r in rows)
    gates={b:all(v['passes'] for k,v in pairs.items() if k.endswith('_'+b)) and
              results[b]['seconds']+common<=2*(results['conventional']['seconds']+common) for b in ('provisional','immediate')}
    return dict(frames=len(rows),totals=results,pairs=pairs,eligible=sum(bool(r['provisional']['trace']['queries']) for r in rows),
                provisional_nonempty=sum(r['provisional']['trace'].get('v') is not None for r in rows),
                provisional_changed_basin=sum(bool((r['provisional']['trace'].get('pair') or {}).get('changed_basin')) for r in rows),
                common_seconds=common,passes=gates)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',choices=STUDIES,default='development')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--finite',action='store_true')
    arg=parser.parse_args()
    checks=finite()
    if arg.finite:
        print(checks);sys.exit()
    if arg.out is None:parser.error('--out required')
    arg.out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),Path(__file__).with_name('provisional.py'),Path(__file__).with_name('provisional_design.md')]
    freeze={p.name:hp(p) for p in files}
    (arg.out/'freeze.json').write_text(json.dumps(dict(study=arg.study,sources=freeze,finite=checks),indent=2))
    rows=[]
    for seed in STUDIES[arg.study]:
        row=case(seed,arg.study);rows.append(row)
        (arg.out/f'frame_{seed}.json').write_text(json.dumps(row))
        if len(rows)%16==0:print(len(rows),'complete',flush=True)
    result=aggregate(rows)
    assert freeze=={p.name:hp(p) for p in files}
    (arg.out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
