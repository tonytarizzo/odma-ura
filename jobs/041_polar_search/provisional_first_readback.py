"""Account for the first wide query separately, including the actual count completion rule."""

import argparse
from collections import Counter
import json
from pathlib import Path

from provisional import support_completion
from provisional_trial import BASE,geometry,input_snapshot,make_frame,measure


def read(p):return json.loads(p.read_bytes())


def evaluate(root,phase):
    source=root/('allocation_'+phase)
    summary=read(source/'summary.json')
    inputs=sorted(source.glob('frame_*.json'))
    assert len(inputs)==summary['frames']==128
    cases=[]
    for f in inputs:
        r=read(f)
        seed=r['seed'];truth=Counter(dict(r['truth']))
        if phase=='development':
            b=read(BASE/'count_growth/main'/f.name)['arms']['count_growth']
        else:b=read(BASE/'paper_position/terminal_local/main'/f.name)['baseline']
        bank=set(b['bank'])
        physical=False
        if 'first' in r:
            bank.update(r['first']['ids']);fit=Counter(dict(r['intermediate']))
            absent=bank-set(fit)
            room=100-fit.total()
            assert room>=0
            if room==0:out=fit
            elif len(absent)<=room:out=fit+Counter(absent)
            else:
                m,_=geometry(seed);sc,labels=make_frame(m,seed,0)
                assert input_snapshot(sc)==r['input'] and Counter(labels)==truth
                out,_=support_completion(sc,fit,bank);physical=True
            initial=measure(out,bank,truth)
            if r['h']==1:assert dict(initial['action'])==dict(r['incumbent']['action'])
        else:initial=r['incumbent']
        cases.append(dict(seed=seed,h=r['h'],physical=physical,incumbent=r['incumbent']['misses'],first=initial['misses'],
                          first_false=initial['false'],first_cost=r.get('first_seconds',0.),
                          **{n:r['arms'][n]['misses'] for n in ('raw','occupied','original_one','evidence')}))
    result={}
    for k,pred in (('all',lambda r:True),('saturated',lambda r:r['h']==0),('one',lambda r:r['h']==1),('many',lambda r:r['h']>1)):
        rows=[r for r in cases if pred(r)]
        result[k]=dict(frames=len(rows),**{m:sum(r[m] for r in rows) for m in ('incumbent','first','first_false','first_cost','raw','occupied','original_one','evidence')})
    with (source/'first_query.json').open('x') as out:json.dump(dict(rows=cases,groups=result),out,indent=2)
    print(phase,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    for phase in ('development','disjoint'):evaluate(args.root,phase)
