"""Fixed four-arm factorial comparison on the same 48 complete 0.25 dB observations."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import digest,read,write
from framework.polar_conditional_serial import prefix as conditional_prefix
import native_complete

ARMS=['held','both','online','combined']
SPANS={'waterfall_a':(989201,989224),'waterfall_b':(989301,989324)}


def prepare(out):
    files=[Path(__file__),HERE/'interaction_design.md',HERE.parent/'native_complete.py',HERE.parent/'native_model.py',HERE.parent/'native_serial.py',
           native_complete.ROOT/'framework/polar_conditional_serial.py',native_complete.ROOT/'framework/polar_two_raw.py']
    write(out/'interaction_freeze.json',dict(seeds=SPANS[out.name],db=.25,sources={p.name:digest(p) for p in files}))


def collect(panel, *, shard=None):
    lo,hi=SPANS[panel];base=native_complete.OUT;full=shard is not None
    if full:base=native_complete.ROOT/'results/dec42_native_interaction_hpc'
    out=base/panel;out.mkdir(parents=True,exist_ok=True)
    if not full:prepare(out)
    prior=native_complete.prefix
    def provider(s,k):return conditional_prefix(s) if k=='combined' else prior(s,k)
    with patch.object(native_complete,'OUT',base),patch.object(native_complete,'prefix',provider):
        for seed in (range(lo,hi+1) if shard is None else [lo+shard]):
            native_complete.run(seed,ARMS if full else ['both','online'],panel,.25)
            receipts=[read(out/f'{k}_{seed}.json') for k in ARMS]
            assert all(r['y']==receipts[0]['y'] and r['labels']==receipts[0]['labels'] and r['ebn0']==.25 for r in receipts)


def stats(rows,candidate,other):
    d=[r[other]['raw']['misses']-r[candidate]['raw']['misses'] for r in rows];false=sum(r[candidate]['raw']['false']-r[other]['raw']['false'] for r in rows)
    cost=sum(r[candidate]['raw']['all_in'] for r in rows)/sum(r[other]['raw']['all_in'] for r in rows)
    return dict(saved=sum(d),extra_false=false,wins=sum(v>0 for v in d),ties=d.count(0),losses=sum(v<0 for v in d),leave_best=sum(d)-max(0,*d),
                worst_loss=-min(0,*d),ratio=cost)


def reduce(base):
    results={};all_rows=[];rng=np.random.default_rng(428740);resample=[];pairs=[('combined','online'),('combined','both'),('combined','held'),('online','held'),('both','held')]
    def value(r,k):return r[k]['raw']['misses']
    def interaction(r):return value(r,'online')+value(r,'both')-value(r,'held')-value(r,'combined')
    for panel,(lo,hi) in SPANS.items():
        rr=[{k:read(base/panel/f'{k}_{seed}.json') for k in ARMS} for seed in range(lo,hi+1)]
        for r in rr:assert all(r[k]['y']==r['held']['y'] and r[k]['labels']==r['held']['labels'] for k in ARMS)
        resample.append(len(all_rows)+rng.integers(len(rr),size=(30000,len(rr))));all_rows.extend(rr)
        results[panel]=dict(totals={k:{v:sum(r[k]['raw'][v] for r in rr) for v in ('misses','false','all_in')} for k in ARMS},
                            pairs={f'{a}_vs_{b}':stats(rr,a,b) for a,b in pairs},interaction=sum(map(interaction,rr)))
    ix=np.concatenate(resample,axis=1);results['pooled']={};summary=results['pooled']
    summary['totals']={k:{v:sum(r[k]['raw'][v] for r in all_rows) for v in ('misses','false','all_in')} for k in ARMS};summary['pairs']={}
    for a,b in pairs:
        v=stats(all_rows,a,b);d=np.array([value(r,b)-value(r,a) for r in all_rows]);v['ci']=np.quantile(d[ix].mean(axis=1)/100,[.025,.975]).tolist();summary['pairs'][f'{a}_vs_{b}']=v
    ivec=np.array(list(map(interaction,all_rows)));summary['interaction']=int(ivec.sum());summary['interaction_ci']=np.quantile(ivec[ix].mean(axis=1)/100,[.025,.975]).tolist()
    summary['counters']={k:dict(native=sum(r[k]['prefix']['native_calls'] for r in all_rows),continuation=sum(r[k]['prefix']['continuation_calls'] for r in all_rows),
                                   native_big=sum(r[k]['native']['misses']>=50 for r in all_rows),complete_big=sum(r[k]['raw']['misses']>=50 for r in all_rows)) for k in ARMS}
    claim=True
    for name in ['combined_vs_online','combined_vs_both']:
        for panel in SPANS:
            v=results[panel]['pairs'][name];claim &= v['saved']>0 and v['wins']>=3 and v['extra_false']<=v['saved'] and v['ratio']<=2
        u=summary['pairs'][name];claim &= u['leave_best']>0 and u['ci'][0]>0
    summary['incremental_claim']=bool(claim);summary['superadditive_claim']=all(results[p]['interaction']>0 for p in SPANS) and summary['interaction_ci'][0]>0
    write(base/'waterfall_interaction.json',results);print(results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--panel',choices=SPANS);p.add_argument('--shard',type=int);p.add_argument('--reduce',action='store_true');p.add_argument('--hpc',action='store_true')
    a=p.parse_args()
    if a.reduce:reduce(native_complete.ROOT/'results/dec42_native_interaction_hpc' if a.hpc else native_complete.OUT)
    elif a.shard is not None:
        if not 1<=a.shard<=48:p.error('Use one-based shard 1 through 48')
        n=a.shard-1;collect(list(SPANS)[n//24],shard=n%24)
    elif a.panel:collect(a.panel)
    else:p.error('Specify a local --panel, standalone --shard, or --reduce')
