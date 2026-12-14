"""Paired complete trajectory cost and conditional multiset decision."""
import argparse
from collections import Counter
from itertools import product
import time
import numpy as np
from scipy.special import softmax

from frames import OUT,PANELS,counts,frame,read,write
from box import CountBank,box_action,reconcile
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan
from tests.polar_count_cavity_test import smoke_scenario


def finite():
    s,_=smoke_scenario();ids=[209,210,1258];bank=CountBank(s,ids);rng=np.random.default_rng(226)
    acts=[Counter({w:v for w,v in zip(ids,x) if v>0}) for x in product(range(s.k+1),repeat=3) if sum(x)<=s.k]
    for _ in range(120):
        a,b=[acts[j] for j in rng.integers(len(acts),size=2)]
        out,meta=box_action(s,bank,a,b,verify=True)
        l=a&b;u=a|b;scope=[v for v in acts if not (v-u) and not (l-v)]
        prob=softmax([bank.objective(bank.vector(z)) for z in scope])
        reward=lambda t:sum(q*(Counter(t)&z).total() for z,q in zip(scope,prob,strict=True))
        assert abs(reward(out)-max(reward(t) for t in acts))<2e-11
        fallback,_=box_action(s,bank,a,b,cap=0,verify=True)
        assert sum(fallback.values())<=s.k
    print('120 exhaustive Bayes actions, repeated counts and Gram likelihood comparisons')


def stage(panel,seed):
    pref=read(OUT/panel/f'prefix_{seed}.json');main=read(OUT/panel/f'frame_{seed}.json');s,truth,g=frame(seed)
    branch={};base_time={};arms={}
    for k in ('held','scalar'):
        d=pref['prefix'][k];t=time.perf_counter()
        a,m=scan(s,dict(d['output']),{j:d[j] for j in ('bank','cancellation_action','complete')})
        a,m=rate(s,a,m);assert a==dict(main['arms'][k+'_scan_rate']['action'])
        branch[k]=(a,m);base_time[k]=d['seconds']+time.perf_counter()-t
        arms[k]=dict(**counts(a,truth),seconds=base_time[k]+pref['geometry_seconds'])
    held,hm=branch['held'];alt,am=branch['scalar'];h=s.k-sum(c for _,c in hm['cancellation_action'])
    buy=h>0 or hm['rate_challenge']['issued']
    for mode in ('box','union'):
        t=time.perf_counter();o,details=reconcile(s,held,hm,alt,am,mode,verify=False);cost=time.perf_counter()-t
        arms[mode]=dict(**counts(o,truth),seconds=sum(base_time.values())+cost+pref['geometry_seconds'],details=details)
        arms['gated_'+mode]=arms[mode] if buy else arms['held']
    return dict(seed=seed,buy=buy,arms=arms)


def summarize(rows):
    keys=list(rows[0]['arms']);t={k:{j:sum(r['arms'][k][j] for r in rows) for j in ('misses','false','seconds')} for k in keys}
    ref=min(('held','scalar'),key=lambda k:(t[k]['misses'],t[k]['false'],t[k]['seconds']))
    acceptable=[]
    for k in ('box','union','gated_box','gated_union'):
        good=t[k]['seconds']<=2*t[ref]['seconds']
        for base in ('held','scalar'):
            d=[r['arms'][base]['misses']-r['arms'][k]['misses'] for r in rows]
            good=good and sum(d)>=2 and sum(v>0 for v in d)>=2 and t[k]['false']-t[base]['false']<=sum(d)
        if good:acceptable.append(k)
    best=min(acceptable,key=lambda k:(t[k]['misses'],t[k]['false'],t[k]['seconds'])) if acceptable else None
    return dict(totals=t,eligible=acceptable,nomination=best)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['finite','development','A','B']);a=p.parse_args()
    if a.task=='finite':finite()
    else:
        root=OUT/'box';out=root/a.task;out.mkdir(exist_ok=True,parents=True)
        if a.task!='development':assert read(root/'development'/'summary.json')['nomination']
        rows=[]
        for seed in PANELS[a.task]:
            while not (OUT/a.task/f'frame_{seed}.json').exists():time.sleep(2)
            r=stage(a.task,seed);write(out/f'{seed}.json',r);rows.append(r);print(seed,flush=True)
        summary=summarize(rows);write(out/'summary.json',summary);print(summary)
