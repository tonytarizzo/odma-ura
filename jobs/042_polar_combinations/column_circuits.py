"""First cross-column linear dependencies after the full first-constituent projection."""
from collections import Counter,defaultdict
from itertools import combinations

import numpy as np

from frames import OUT,write
from parity_census import census
from baselines.polar import PolarCode


def relations(G,e,lanes):
    cells,_,_=census(G,e,lanes);by_sum=defaultdict(list)
    for j,k in combinations(range(len(cells)),2):
        for a in cells[j]-{0}:
            for b in cells[k]-{0}:by_sum[a^b].append(((j,a),(k,b)))
    groups=defaultdict(set)
    for pairs in by_sum.values():
        if len(pairs)<2:continue
        for a,b in combinations(pairs,2):
            p=tuple(sorted(a+b));cols=tuple(j for j,v in p)
            if len(set(cols))==4:groups[cols].add(tuple(v for j,v in p))
    return cells,groups


if __name__=='__main__':
    out=OUT/'sector'
    for b in (87,88):
        c=PolarCode(b,512,16,128);G=c.encode(np.eye(b,dtype=np.uint8));e=int((c.information[:b]<320).sum())
        cells,groups=relations(G,e,8);hist=Counter(map(len,groups.values()))
        selected=[];covered=set()
        for key,forms in sorted(groups.items(),key=lambda t:(-len(t[1]),t[0])):
            if not covered.intersection(key):
                covered.update(key);selected.append((key,len(forms)))
        d=dict(b=b,quadruples=len(groups),relations=sum(map(len,groups.values())),histogram=dict(hist),
               selected=selected,covered=len(covered))
        write(out/f'circuits_{b}.json',d);print(d,flush=True)
