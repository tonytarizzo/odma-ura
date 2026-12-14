"""Exact finite-panel distribution under uniform fixed-count paid-query allocation."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path


def ways(data,m):
    layers=[Counter({0:1})]+[Counter() for _ in range(m)]
    for i,d in enumerate(data):
        for j in range(min(i+1,m),0,-1):
            for total,n in layers[j-1].items():
                layers[j][total+d]+=n
    assert sum(layers[m].values())==math.comb(len(data),m)
    return layers[m]


def assess(groups):
    dist=Counter({0:1});mean=Fraction(0); false=Fraction(0); realized=0; cells=[]
    for rows in groups:
        paid=sum(r['gated']['trace']['issued'] for r in rows)
        gains=[r['incumbent']['misses']-r['always']['misses'] for r in rows]
        fp=[r['incumbent']['false']-r['always']['false'] for r in rows]
        actual=sum(r['incumbent']['misses']-r['gated']['misses'] for r in rows)
        if rows:
            mean+=Fraction(paid*sum(gains),len(rows))
            false+=Fraction(paid*sum(fp),len(rows))
        q=ways(gains,paid);new=Counter()
        for a,n in dist.items():
            for b,o in q.items():new[a+b]+=n*o
        dist=new;realized+=actual
        cells.append(dict(cases=len(rows),calls=paid,eligible_total_savings=sum(gains),
                          actual_gated_savings=actual,actual_false_savings=sum(r['incumbent']['false']-r['gated']['false'] for r in rows)))
    den=sum(dist.values());tail=sum(v for k,v in dist.items() if k>=realized)
    assert Fraction(sum(k*v for k,v in dist.items()),den)==mean
    return dict(cells=cells,mean=float(mean),mean_false_savings=float(false),actual=realized,
                probability_at_least_actual=tail/den,outcomes=den,tail=tail)


def main(path):
    test=[-1,1,2,0,0,1,-1]
    for m in range(len(test)+1):assert ways(test,m)==Counter(map(sum,combinations(test,m)))
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))]
    assert len(rows)==len({r['seed'] for r in rows})==128
    for r in rows:
        target=r['always'] if r['gated']['trace']['issued'] else r['incumbent']
        assert target['action']==r['gated']['action']
    pool=[r for r in rows if r['always']['trace']['issued']]
    return dict(unstratified=assess([pool]),stratified=assess([[r for r in pool if (min(2,r['pre_h'])==h)] for h in range(3)]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('panel',type=Path)
    args=parser.parse_args();res=main(args.panel)
    with (args.panel/'random_allocation.json').open('x') as f:json.dump(res,f,indent=2)
    print(res,flush=True)
