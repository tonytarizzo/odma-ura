"""Evaluate frozen two-wide policies from live cold-prefix receipts; verify normal entries separately."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

import provisional_allocate_trial as trial
from provisional_allocate import RULES,run
from provisional_shared import save
from provisional_trial import geometry,hp,input_snapshot,make_frame,measure

def read(path):return json.loads(path.read_bytes())


def active(dev,disjoint):
    d,v=read(dev/'summary.json'),read(disjoint/'summary.json')
    allowed=[]
    simple=next((rule for rule in d['advance'] if rule!='evidence'),None)
    for rule in d['advance']:
        if not v['gates'][rule]:continue
        if rule=='evidence' and simple:
            contrast=v['pairs'][simple+'_evidence']
            if contrast['better']<2 or contrast['saved']<2:continue
        allowed.append(rule)
    return allowed


def from_record(seed,source,receipt):
    row,anchor=read(source),read(receipt)
    assert seed==row['seed']==anchor['seed'] and hp(source)==anchor['record_sha256'] and anchor['meta']['complete']
    m,_=geometry(seed);sc,labels=make_frame(m,seed,0)
    assert labels==row['truth'] and input_snapshot(sc)==row['input']
    return sc,Counter(labels),anchor['meta'],dict(anchor['action']),row['incumbent'],dict(
        geometry=row['geometry_seconds'],base_seconds=row['base_seconds'],incumbent_extra=row['magnitude_seconds'],
        receipt_sha256=hp(receipt),rate_source_sha256=hp(source))


def complete(out,sources,seeds,rules):
    rows=[read(out/f'frame_{s}.json') for s in seeds]
    assert [r['seed'] for r in rows]==list(seeds) and len({r['input']['arrays']['y'] for r in rows})==len(rows)
    for row in rows:
        seed=row['seed']; receipt=sources/'prefix_receipts'/f'frame_{seed}.json'; anchor=read(receipt)
        assert hp(receipt)==row['costs']['receipt_sha256'] and anchor['record_sha256']==row['costs']['rate_source_sha256']
        truth=Counter(dict(row['truth']))
        for mode in row['arms']:
            arm=row['arms'][mode]
            bank=set(anchor['meta']['bank'])
            if row.get('first'):
                bank.update(row['first']['ids']);bank.update(row['second'][arm['mode']]['ids'])
            action=dict(arm['action']); score=measure(action,bank,truth)
            assert set(action)<=bank and sum(action.values())<=100 and all(type(c) is int and c>0 for c in action.values())
            assert set(score)-{'action'}<set(arm) and all(arm[k]==v for k,v in score.items() if k!='action')
    eligible=[r['seed'] for r in rows if 'first' in r];inactive=[r['seed'] for r in rows if 'first' not in r]
    cold=sorted(set(eligible[:1]+eligible[-1:]+inactive[:1]))
    for seed in cold:
        m,_=geometry(seed);sc,_=make_frame(m,seed,0)
        row=rows[seed-seeds[0]]
        for rule in rules:
            counts,meta=run(sc,rule=rule)
            arm=row['arms'][rule]
            assert counts==dict(arm['action']) and meta['eligible']==bool(arm['calls'])
            if meta['eligible']:
                assert dict(meta['intermediate'])==dict(row['intermediate']) and meta['second']['mode']==arm['mode']
                assert all(meta['first'][k]==row['first'][k] and meta['second']['query'][k]==row['second'][arm['mode']][k]
                           for k in ('ids','pattern','llr_sha256','metrics'))
    rng=np.random.default_rng([410972,seeds[0]])
    totals={}
    for arm in rows[0]['arms']:
        values=[r['arms'][arm] for r in rows]
        totals[arm]={key:sum(v[key] for v in values) for key in ('misses','false','floor','calls','seconds')}
        totals[arm]['occupied']=sum(v['mode']=='occupied' for v in values)
    totals['incumbent']={key:sum(r['incumbent'][key] for r in rows) for key in ('misses','false','floor')}
    common=sum(r['costs']['base_seconds']+r['costs']['geometry'] for r in rows)
    paper=dict(frames=len(rows),totals=totals,common_seconds=common)
    paired={}
    for target in rules:
        for comp in ('incumbent','raw','occupied','original_one'):
            if comp==target:continue
            d=np.array([(r['incumbent'] if comp=='incumbent' else r['arms'][comp])['misses']-r['arms'][target]['misses'] for r in rows])
            w,l=int((d>0).sum()),int((d<0).sum())
            boot=rng.choice(d,(20000,len(d)),replace=True).mean(axis=1)/100
            f=totals[target]['false']-totals[comp]['false']
            paired[comp+'_'+target]=dict(missed_copy_savings=int(d.sum()),wins=w,losses=l,extra_false=f,
                    leave_best=int(d.sum()-max(0,d.max())),worst_regression=int(-min(0,d.min())),
                    passes=bool(w>=2 and d.sum()>max(0,d.max()) and d.min()>=-2 and f<=d.sum()),
                    p=binomtest(w,w+l,.5,alternative='greater').pvalue if w+l else 1.,
                    gain_pupe_95=np.quantile(boot,[.025,.975]).tolist())
    paper.update(cold_replays=cold,promoted_rules=rules,uncertainty=paired,
                 incumbent_geometry_seconds=paper['common_seconds']+sum(r['costs']['incumbent_extra'] for r in rows))
    return paper


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    study=args.root; rules=active(study/'allocation_development',study/'allocation_disjoint')
    if not rules:raise SystemExit('No preregistered allocation candidate advanced')
    paths=[Path(__file__),*(Path(__file__).with_name(f) for f in ('provisional_allocate.py','provisional_allocate_trial.py',
           'provisional_allocate_design.md','provisional_rate.py','provisional.py','provisional_shared.py','provisional_shared_design.md'))]
    hashes={f.name:hp(f) for f in paths}
    for name in ('confirmation','replication'):
        pool=study/'rate_fresh'/name;out=study/'allocation_fresh'/name;out.mkdir(parents=True,exist_ok=True)
        seeds=trial.SEEDS[name]
        freeze=dict(rules=rules,finite=trial.finite(),source=hashes,seeds=list(seeds))
        if (out/'freeze.json').exists():assert read(out/'freeze.json')==freeze
        else:save(out/'freeze.json',freeze)
        for i,seed in enumerate(seeds):
            source=pool/f'frame_{seed}.json';receipt=pool/'prefix_receipts'/source.name;dest=out/source.name
            while not receipt.exists():time.sleep(3)
            if dest.exists():
                assert read(dest)['costs']['receipt_sha256']==hp(receipt)
                continue
            def recovered(s,_):
                assert s==seed
                return from_record(s,source,receipt)
            arms=tuple(k for k in RULES if k!='evidence' or k in rules)
            with patch.object(trial,'original',recovered),patch.object(trial,'RULES',arms):
                row=trial.case(seed,name,None)
            save(dest,row)
            if (i+1)%8==0:print(name,i+1,'portfolio frames complete',flush=True)
        assert hashes=={f.name:hp(f) for f in paths}
        report=complete(out,pool,seeds,rules);save(out/'summary.json',report);print(name,'verified',report['totals'],flush=True)
