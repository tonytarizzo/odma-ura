"""Recompute count metrics, frame pairing, whole-arm costs and frame-cluster uncertainty."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np

from frames import OUT,PANELS,read,write
from trial import CONTROLS,totals,pair


def check_counts(arm,truth):
    action=dict(arm['action'])
    assert len(action)==len(arm['action']) and sum(action.values())<=truth.total()
    assert all(type(k) is int and 0<=k<1<<100 and type(v) is int and v>0 for k,v in action.items())
    overlap=sum(min(c,truth[w]) for w,c in action.items())
    assert (arm['misses'],arm['false'])==(truth.total()-overlap,sum(action.values())-overlap)
    if 'fitted' in arm:
        fitted=Counter(dict(arm['fitted']))
        assert (fitted-Counter(action)).total()==0 and 0<=arm['bank_missing']<=arm['misses']


def verify(panel):
    rows=[];checks=0
    p=OUT/panel;freeze=read(p/'decision_freeze.json')
    for seed in PANELS[panel]:
        base=read(p/f'prefix_{seed}.json');r=read(p/f'frame_{seed}.json')
        assert seed==base['seed']==r['seed'] and base['y']==r['y']
        truth=Counter(base['labels']);assert truth.total()==100
        for key,arm in r['arms'].items():
            if key=='prefix_results':
                for a in arm.values():check_counts(a,truth);checks+=1
            else: check_counts(arm,truth);checks+=1
        for k,t in r['progress_histories'].items():
            front=k.split('_')[0]
            h0=100-sum(c for _,c in base['prefix'][front]['cancellation_action'])
            assert len(t)<=min(h0+1,4)+h0 and len({(q['pattern'],q['llr_sha256']) for q in t})==len(t)
        rows.append(r)
    s=read(p/'summary.json')
    assert s['totals']==totals(rows)
    assert all(s['pairs'][k]==pair(rows,k,s['nomination']) for k in s['totals'])
    if panel!='development':assert freeze['nomination']==s['nomination']
    return rows,checks


def intervals(blocks,arm,other):
    rng=np.random.default_rng(24302);samples=np.zeros(16000)
    differences=[]
    for rows in blocks:
        d=np.array([r['arms'][other]['misses']-r['arms'][arm]['misses'] for r in rows])
        ix=rng.integers(len(d),size=(len(samples),len(d)))
        samples+=d[ix].sum(axis=1);differences.extend(d.tolist())
    out=pair(sum(blocks,[]),other,arm)
    n=len(differences)
    ordered=sorted(differences,reverse=True)
    out.update(ci_copies_per_frame=np.quantile(samples/n,[.025,.975]).tolist(),
               saved_drop_two=sum(ordered[2:]),largest=ordered[0],
               signed_histogram=sorted(Counter(differences).items()))
    del out['diffs']
    return out


def gate(blocks,arm,controls):
    pairs={};passed=True
    sums=[totals(x) for x in blocks]
    for k in controls:
        tests=[];pooled=intervals(blocks,arm,k)
        for rows,t in zip(blocks,sums,strict=True):
            p=pair(rows,k,arm)
            rec=dict(saved=p['saved'],wins=p['wins'],ties=p['ties'],losses=p['losses'],leave_best=p['leave_best'],
                     false_added=t[arm]['false']-t[k]['false'],time_ratio=t[arm]['seconds']/t[k]['seconds'])
            rec['passes']=rec['saved']>0 and rec['wins']>=2 and rec['false_added']<=rec['saved'] and rec['time_ratio']<=2
            tests.append(rec)
        ok=all(v['passes'] for v in tests) and pooled['leave_best']>0
        pairs[k]=dict(per_cohort=tests,pooled=pooled,passes=ok);passed=passed and ok
    return dict(passes=passed,comparisons=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['development','primary']);a=p.parse_args()
    if a.task=='development':
        r,n=verify('development');print('checked',n,'whole-arm development count readouts')
    else:
        sets=[verify(k) for k in ('A','B')];blocks=[x[0] for x in sets]
        assert len({r['y'] for b in blocks for r in b})==128
        arm=read(OUT/'development'/'summary.json')['nomination']
        record=dict(checked=sum(x[1] for x in sets),choice=arm,totals=totals(sum(blocks,[])),
                    primary=gate(blocks,arm,CONTROLS))
        write(OUT/'primary_audit.json',record);print('checked',record['checked'],'count actions; gate',record['primary']['passes'])
