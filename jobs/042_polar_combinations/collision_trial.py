"""Check the four-state channel and retry on the entire historical held-scan endpoint."""
import argparse
from collections import Counter
from scipy.special import logsumexp
import numpy as np

from frames import OUT,PANELS,counts,frame,read,write
from collision import finish,first_llr,pair_ratio
from framework.polar_count_cavity import cavity_query
from framework.polar_full_pattern import CountBank
from framework.polar_terminal_scan import finish as scan
from framework.polar_rate_challenge import finish as challenge


def finite():
    rng=np.random.default_rng(173)
    for _ in range(160):
        a=rng.uniform(.02,1.);r=rng.normal();v=rng.uniform(.1,.7)
        l=np.array([[-(r-a*(u+w))**2/(2*v) for w in (1,-1)] for u in (1,-1)])
        b=a*r/v;k=a*a/(2*v)
        np.testing.assert_allclose(first_llr(b,k),logsumexp(l[0])-logsumexp(l[1]),atol=2e-14)
        for const in (0,1):
            z=l[0,0] if const else logsumexp(l)-np.log(4.)
            np.testing.assert_allclose(pair_ratio(b,k,const),z+r*r/(2*v),atol=2e-14)
    assert Counter((3,3)).total()==2 and Counter((3,3))[3]==2
    print("480 physical mixture identities and repeated-pair representation",flush=True)


def stage(seed):
    pref=read(OUT/'development'/f'prefix_{seed}.json')
    det=read(OUT/'development'/f'frame_{seed}.json')['arms']['held_scan_rate']
    s,labels,_=frame(seed);assert labels==pref['labels']
    h=100-sum(c for _,c in det['fitted'])
    results={}
    if h<2:
        return dict(seed=seed,h=h,arms={k:{**counts(dict(det['action']),labels),'queries':[]} for k in ('base','raw','gaussian','mixture')})
    d=pref['prefix']['held'];base=dict(d['output']);m={k:d[k] for k in ('bank','cancellation_action','complete')}
    a,t=scan(s,base,m);out,meta=challenge(s,a,t)
    assert out==dict(det['action']) and meta['cancellation_action']==[tuple(y) for y in det['fitted']]
    init=Counter(dict(m['cancellation_action']));b=CountBank(s,m['bank']);raw=s.y-b.matrix@b.vector(init)
    previous=[(q['pattern'],cavity_query(s,init,raw,q['pattern'])[0].tobytes()) for q in t['terminal_queries']]
    results['base']=dict(**counts(out,labels),queries=[])
    for kind in ('raw','gaussian','mixture'):
        action,close=finish(s,out,meta,kind,previous)
        results[kind]=dict(**counts(action,labels),**close['collision'])
    return dict(seed=seed,h=h,arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['finite','dev']);a=p.parse_args()
    if a.task=='finite':finite()
    else:
        out=OUT/'collision';out.mkdir(exist_ok=True)
        for seed in PANELS['development']:
            write(out/f'{seed}.json',stage(seed));print(seed,flush=True)
