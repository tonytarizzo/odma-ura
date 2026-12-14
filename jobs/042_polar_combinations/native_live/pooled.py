"""Joint readback of two prospectively disjoint populations at one fixed energy."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from frames import read,write
from native_complete import OUT


def main(phase):
    if phase=='online':
        spans=[('online_a',988065,988096),('online_b',988097,988128)];arm='online';energie=.5
    else:
        spans=[('waterfall_a',989201,989224),('waterfall_b',989301,989324)];arm='combined';energie=.25
    tables={};all_rows=[];seeds=[];draws=[];rng=np.random.default_rng(428733)
    for panel,lo,hi in spans:
        f=OUT/panel;rows=[]
        for seed in range(lo,hi+1):
            r0=read(f/f'held_{seed}.json');r1=read(f/f'{arm}_{seed}.json');assert r0['y']==r1['y'] and r0['labels']==r1['labels'] and r0['ebn0']==r1['ebn0']==energie
            entry={}
            for k,r in [('held',r0),(arm,r1)]:
                truth=Counter(r['labels']);a=Counter(dict(r['raw']['action']));v=r['raw']
                assert (truth-a).total()==v['misses'] and (a-truth).total()==v['false']
                entry[k]=dict(misses=v['misses'],false=v['false'],native_missed=r['native']['misses'],native_false=r['native']['false'],
                              native_calls=r['prefix']['native_calls'],seconds=v['all_in'],native_big=int(r['native']['misses']>=50),big=int(v['misses']>=50))
            rows.append(entry);seeds.append(seed)
        draws.append(len(all_rows)+rng.integers(len(rows),size=(30000,len(rows))))
        all_rows+=rows;tables[panel]=analyze(rows,arm)
    assert len(seeds)==len(set(seeds));pooled=analyze(all_rows,arm);ix=np.concatenate(draws,axis=1)
    for k in ('held',arm):
        m=np.array([r[k]['misses'] for r in all_rows]);pooled['totals'][k]['pupe_ci']=np.quantile(m[ix].mean(axis=1)/100,[.025,.975]).tolist()
    d=np.array([r['held']['misses']-r[arm]['misses'] for r in all_rows]);pooled['difference_pupe_ci']=np.quantile(d[ix].mean(axis=1)/100,[.025,.975]).tolist()
    pooled['delta_by_frame']=d.tolist();res=dict(phase=phase,db=energie,panels=tables,pooled=pooled)
    write(OUT/f'{phase}_pooled.json',res);print(res,flush=True)


def analyze(rows,arm):
    ks=('held',arm);totals={k:{v:sum(r[k][v] for r in rows) for v in rows[0][k]} for k in ks}
    ds=[r['held']['misses']-r[arm]['misses'] for r in rows];n=len(rows);wins=sum(v>0 for v in ds);loss=sum(v<0 for v in ds)
    return dict(frames=n,totals=totals,net=sum(ds),leave_best=sum(ds)-max(0,*ds),wins=wins,ties=n-wins-loss,losses=loss,
                worst_loss=-min(0,*ds),p_sign=binomtest(wins,wins+loss,.5).pvalue if wins+loss else 1.)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['online','waterfall']);main(p.parse_args().phase)
