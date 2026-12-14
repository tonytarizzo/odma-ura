"""Exact optimal one/two arbitrary global suffix parity exposures on the existing column partition."""
from collections import Counter
from itertools import combinations
import numpy as np
from frames import OUT,write
from baselines.polar import PolarCode


def span(rows):
    values={0}
    for row in rows:
        if row not in values:values.update([k^row for k in values])
    return values


def census(G,early,lanes):
    subs=G[early:].reshape(G.shape[0]-early,lanes,-1);n=subs.shape[2]
    counts={};spaces=[]
    for j in range(n):
        masks=[sum(int(v)<<i for i,v in enumerate(row)) for row in subs[:,:,j].T]
        subset=span(masks);spaces.append(subset)
        for f in subset-{0}:counts[f]=counts.get(f,0)|(1<<j)
    one=Counter(int(v.bit_count()-1) for v in counts.values())
    pairs={}
    for f,g in combinations(counts,2):
        triple=tuple(sorted((f,g,f^g)))
        if triple in pairs:continue
        a,b,c=[counts.get(t,0) for t in triple]
        saving=a.bit_count()+b.bit_count()+c.bit_count()-(a&b&c).bit_count()-2
        pairs[triple]=saving
    return spaces,one,pairs


def dense_check():
    rng=np.random.default_rng(2337)
    for _ in range(40):
        G=rng.integers(2,size=(6,12),dtype=np.uint8)
        cells,hist,pairs=census(G,2,3)
        if not pairs:continue
        for triple,delta in pairs.items():
            F={0,*triple};exact=sum(len(s&F).bit_length()-1 for s in cells)-2
            assert delta==exact
            # Direct conditional column images, using all 16 suffix sources.
            vals=np.arange(16);U=((vals[:,None]>>np.arange(4))&1).astype(np.uint8)
            cond=np.array([all(not (int(t)&f).bit_count()%2 for f in triple) for t in vals])
            x=(U@G[2:]%2).reshape(16,3,4)
            difference=sum((len(np.unique(x[:,:,j],axis=0)).bit_length()-1)-(len(np.unique(x[cond,:,j],axis=0)).bit_length()-1)
                           for j in range(4))-2
            assert difference==delta
    print('40 exhaustive small suffix-image comparisons',flush=True)


if __name__=='__main__':
    dense_check();out=OUT/'sector';out.mkdir(exist_ok=True)
    for b in (87,88):
        code=PolarCode(b,512,16,128);G=code.encode(np.eye(b,dtype=np.uint8));e=int((code.information[:b]<320).sum())
        spaces,one,pairs=census(G,e,8);two=Counter(pairs.values());best=max(two)
        result=dict(payload=b,early=e,one_histogram=dict(one),two_histogram=dict(two),two_subspaces=len(pairs),
                    largest_reduction=best,examples=[k for k,v in pairs.items() if v==best][:3])
        write(out/f'parities_b{b}.json',result);print(result,flush=True)
