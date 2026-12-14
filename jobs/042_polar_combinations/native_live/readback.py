"""Read-only independent audit of physical pairings, multiplicities, costs and paired uncertainty."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[2]),str(HERE.parents[2]/'jobs/037_polar_tractable')]
from frames import ROOT,read,write
from rollback_frames import geometry
from framework.polar_tractable import integer


def audit(panel,lo,hi,arms,physical):
    folder=ROOT/'results/dec42_study/native'/panel
    reports={}; misses={k:[] for k in arms};fp={k:[] for k in arms};checks=0;shared=0;dups=0;hashes=set()
    for seed in range(lo,hi+1):
        base=None
        for k in arms:
            r=read(folder/f'{k}_{seed}.json');labels=r['labels'];ref=Counter(labels)
            assert r['seed']==seed and r['kind']==k and len(labels)==100
            if base is None:
                base=r;assert r['y'] not in hashes;hashes.add(r['y'])
                shared+=len({w>>87 for w in labels})<100;dups+=len(ref)<100
                if physical and (seed==lo or seed==hi):
                    m,_=geometry(seed);rng=np.random.default_rng([671129,seed,0]);draws=rng.integers(2,size=(100,100),dtype=np.uint8)
                    keys=[int(''.join(map(str,b)),2) for b in draws];assert keys==labels
                    noise=1/(200*(10**(r['ebn0']/10)));y=rng.normal(0.,np.sqrt(noise),30000)
                    # Reapply original CRC/polar encoder and balanced support using the complete 100-bit draw.
                    code=m.code.encode(draws[:,13:]);ids=np.array([w>>87 for w in labels])
                    for p,x in zip(ids,code,strict=True):y[m.positions[p]]+=m.amplitudes[p]*(1-2*x.astype(float))
                    assert hashlib.sha256(y.tobytes()).hexdigest()==r['y'];checks+=1
            assert r['labels']==base['labels'] and r['y']==base['y'] and r['ebn0']==base['ebn0']
            prefix=r['prefix'];assert prefix['complete'] and set(dict(prefix['output']))<=set(prefix['bank'])
            assert sum(c for _,c in prefix['cancellation_action'])<=100
            for stage in ('native','raw','magnitude'):
                v=r[stage];est=Counter(dict(v['action']))
                assert sum(est.values())<=100 and all(type(w) is int and 0<=w<1<<100 and type(n) is int and n>0 for w,n in est.items())
                assert len(v['action'])==len(est) and sum((ref-est).values())==v['misses'] and sum((est-ref).values())==v['false'];checks+=1
                if stage!='native':
                    assert abs(v['all_in']-r['geometry_seconds']-prefix['seconds']-v['seconds'])<1e-7
            misses[k].append(r['raw']['misses']);fp[k].append(r['raw']['false'])
            if physical and panel=='development' and k=='held':
                hist=read(ROOT/f'results/dec35_search_study/chip_dev/frame_{seed}.json');prior=hist['arms']['held']
                assert labels==hist['labels'] and r['y']==hist['y'] and prior['action']==r['magnitude']['action']
                assert prior['native_calls']==prefix['native_calls'] and prior['native_rounds']==prefix['native_rounds']
                assert prior['continuation_calls']==prefix['continuation_calls'] and sorted(prior['native_accepted'])==[q for q,c in r['native']['action']]
                checks+=1
    n=hi-lo+1;rng=np.random.default_rng(440276);draws=rng.integers(n,size=(20000,n))
    for k in arms[1:]:
        d=np.array(misses[arms[0]])-misses[k];f=np.array(fp[arms[0]])-fp[k];wins=int(np.sum(d>0));losses=int(np.sum(d<0))
        reports[k]=dict(missed_saved=int(d.sum()),false_saved=int(f.sum()),best=int(max(d.max(),0)),worst=int(min(d.min(),0)),
                        wins=wins,losses=losses,ties=n-wins-losses,leave_best=int(d.sum()-max(d.max(),0)),
                        paired_pupe_reduction_ci=np.quantile(d[draws].mean(axis=1)/100,[.025,.975]).tolist(),
                        discordant_p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.)
    res=dict(checks=checks,seeds=[lo,hi],shared_placement=shared,repeated_full=dups,paired=reports,physics_endpoints=physical)
    write(folder/f'audit_{"_".join(arms)}.json',res);print(res,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('lo',type=int);p.add_argument('hi',type=int);p.add_argument('arms',nargs='+');p.add_argument('--physical',action='store_true')
    args=p.parse_args();audit(args.panel,args.lo,args.hi,args.arms,args.physical)
