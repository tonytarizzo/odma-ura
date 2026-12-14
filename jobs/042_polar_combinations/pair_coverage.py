"""Two conditional polar searches maximizing covered mass on a finite unordered-pair list."""
from collections import Counter
from itertools import combinations
import sys
import time

import numpy as np
from scipy.special import softmax

from frames import OUT,counts,frame,read,write
from framework.polar_tractable import PolarScenario,integer
from framework.polar_count_growth import run as growth
from framework.polar_terminal_scan import finish as scan
from pair_members import discover,finish


def proposals(pairs,weights):
    vertices=sorted({w for q in pairs for w in q});mass=Counter()
    for pair,weight in zip(pairs,weights,strict=True):
        for w in set(pair):mass[w]+=float(weight)
    order=sorted(vertices,key=lambda w:(-mass[w],w))
    def covered(S):return sum(v for p,v in zip(pairs,weights,strict=True) if any(w in S for w in p))
    options=combinations(vertices,min(2,len(vertices)))
    choice=min(options,key=lambda s:(-covered(s),-max(mass[w] for w in s),s))
    return dict(coverage=sorted(choice,key=order.index),individual=order[:2],leading=list(dict.fromkeys(pairs[0])))


def solve(s,base,m,state):
    names=('one','coverage','individual','leading')
    if state is None:return {k:(base,0,0) for k in names}
    r=state['residual'];v=state['v'];pairs=state['pairs']
    scores=[]
    for w,u in pairs:
        _,x=s.model.symbols(w);_,y=s.model.symbols(u)
        scores.append(-sum((r-x-y)**2)/(2*v)+(np.log(2.) if u!=w else 0.))
    seeds={'one':[state['first']],**proposals(pairs,softmax(scores))};cache={};result={}
    for name,query in seeds.items():
        calls=0;sec=0;out=base
        for w in query:
            if w not in cache:
                t=time.perf_counter();a,extra=finish(s,base,m,{**state,'first':w},'mutual')
                cache[w]=(a,extra['pair_member'],time.perf_counter()-t)
            out,z,dt=cache[w];calls+=z['calls'];sec+=dt
            if z['accepted_pair'] is not None:break
        result[name]=(out,calls,sec)
    return result


def case(seed,dev):
    reference,_,g=frame(seed);model=reference.model;rng=np.random.default_rng([741228,seed])
    p,q=map(int,rng.choice(model.p,2,replace=False))
    u=[integer(v) for v in rng.integers(2,size=(2,model.b),dtype=np.uint8)]
    noise=rng.normal(0,np.sqrt(reference.noise_var),model.n);row={}
    previous=read(OUT/'pair_population'/f'{seed}.json') if dev else None
    for name,second in [('same',p),('distinct',q)]:
        labels=[p<<model.b|u[0],second<<model.b|u[1]];y=noise.copy()
        for w in labels:
            at,x=model.symbols(w);y[model.positions[at]]+=x
        s=PolarScenario(model,y,2,reference.noise_var);t=time.perf_counter();base,m=growth(s);base,m=scan(s,base,m);dt=time.perf_counter()-t
        for endpoint,base,m,prefix in [('complete',base,m,dt),('empty',{},dict(complete=True,bank=[],cancellation_action=[]),0.)]:
            t=time.perf_counter();state=discover(s,m);pre=prefix+time.perf_counter()-t
            result=solve(s,base,m,state);arms={k:dict(**counts(a,labels),calls=c,seconds=g+pre+cost) for k,(a,c,cost) in result.items()}
            if dev:
                ref=previous['rows'][name]['arms']['scan_pair' if endpoint=='complete' else 'from_empty']
                assert dict(arms['one']['action'])==dict(ref['action'])
            row[name+'_'+endpoint]=arms
    return dict(seed=seed,rows=row)


def finite():
    rng=np.random.default_rng(42901)
    for n in range(2,8):
        pairs=list(combinations(range(n),2))+[(i,i) for i in range(n)]
        for _ in range(20):
            prob=rng.dirichlet(np.ones(len(pairs)));q=proposals(pairs,prob)['coverage']
            event=lambda x:sum(v for v,(a,b) in zip(prob,pairs) if a in x or b in x)
            assert abs(event(q)-max(event(v) for v in combinations(range(n),2)))<1e-12
    print('120 exhaustive finite optimal coverage decisions')


if __name__=='__main__':
    arm=sys.argv[1]
    if arm=='finite':finite()
    else:
        start={'development':996001,'confirmation':996101}[arm];root=OUT/'coverage'/arm;root.mkdir(exist_ok=True,parents=True)
        for s in range(start,start+40):
            write(root/f'{s}.json',case(s,arm=='development'));print(s,flush=True)
