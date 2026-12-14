"""Stratified frame intervals for the balanced paper/native and catalogue baselines."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from native_complete import OUT
from frames import read,write


def main():
    all_rows=[];ix=[];rng=np.random.default_rng(428749);endpoints=[];panels={}
    for panel,lo,hi in [('waterfall_a',989201,989224),('waterfall_b',989301,989324)]:
        rr=[]
        for seed in range(lo,hi+1):
            orig=read(OUT/panel/f'controls_{seed}.json');held=read(OUT/panel/f'held_{seed}.json');new=read(OUT/panel/f'combined_{seed}.json')
            assert orig['labels']==held['labels']==new['labels'] and orig['y']==held['y']==new['y']
            if orig['direct_native_replay']:endpoints.append(seed)
            row=dict(native=orig['native'],original=orig['original'],held_magnitude=held['magnitude'],held_two=held['raw'],candidate=new['raw'])
            truth=Counter(orig['labels'])
            for r in row.values():
                action=Counter(dict(r['action']));assert (truth-action).total()==r['misses'] and (action-truth).total()==r['false']
            rr.append(row)
        ix.append(len(all_rows)+rng.integers(len(rr),size=(30000,len(rr))));all_rows.extend(rr)
        panels[panel]={k:{v:sum(r[k][v] for r in rr) for v in ('misses','false','all_in')} for k in rr[0]}
    assert endpoints==[989201,989224,989301,989324];draw=np.concatenate(ix,axis=1);pool={};paired={}
    for k in all_rows[0]:
        vec=np.array([r[k]['misses'] for r in all_rows]);d=vec-np.array([r['candidate']['misses'] for r in all_rows]);n=len(vec);wins=int(np.sum(d>0));losses=int(np.sum(d<0))
        pool[k]={v:sum(r[k][v] for r in all_rows) for v in ('misses','false','all_in')}
        pool[k]['pupe_ci']=np.quantile(vec[draw].mean(axis=1)/100,[.025,.975]).tolist()
        if k!='candidate':
            paired[k]=dict(saved=int(d.sum()),wins=wins,losses=losses,ties=n-wins-losses,leave_best=int(d.sum()-max(0,d.max())),
                           reduction_ci=np.quantile(d[draw].mean(axis=1)/100,[.025,.975]).tolist(),
                           sign_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.)
    answer=dict(panels=panels,pooled=pool,paired=paired,independent_native_replays=endpoints);write(OUT/'waterfall_controls_pooled.json',answer);print(answer,flush=True)


if __name__=='__main__':main()
