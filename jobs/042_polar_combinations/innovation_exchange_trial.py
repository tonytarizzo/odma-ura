"""Prospective cross-pattern swap controls, with exact enumerations of finite normalized sign mixtures."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from innovation_dual import CountBank, PolarCode
from innovation_exchange import all_pairs, issue, queries
from innovation_trial import OUT,PANELS,hp,measure,reconstruct,write


def finite():
    rng=np.random.default_rng(425001);n=13;P=6;l=4;fixed=np.array([True,False,False,False])
    signs=np.array([(1,*v) for v in product([-1.,1.],repeat=3)])
    tests=0
    for _ in range(12):
        ix=np.array([rng.choice(n,l,replace=False) for i in range(P)])
        a=rng.uniform(.1,1,size=(P,l));a/=np.linalg.norm(a,axis=1)[:,None]
        model=SimpleNamespace(n=n,p=P,keys=[0,1,2,4],positions=ix,amplitudes=a,split=lambda w:divmod(w,8))
        ids=rng.choice(P*8,4,replace=False).tolist()
        atoms={w:(ix[w//8],a[w//8]*signs[w%8]) for w in ids}
        fit=Counter({ids[0]:2,**dict.fromkeys(ids[1:],1)})
        r=rng.normal(size=n);v=rng.uniform(.1,2)
        words,scores=all_pairs(model,r,atoms,fit,v)
        for j,w in enumerate(words):
            z=r.copy();z[atoms[w][0]]+=atoms[w][1]
            for q in range(P):
                if q==w//8:assert scores[j,q]==-np.inf;continue
                diffs=[]
                for sig in signs:
                    new=z.copy();new[ix[q]]-=a[q]*sig
                    diffs.append((r@r-new@new)/(2*v))
                np.testing.assert_allclose(scores[j,q],math.log(fit[w])+logsumexp(diffs)-math.log(len(signs)),atol=2e-13)
                tests+=1
    return dict(finite_swap_sums=tests)


def case(seed,study):
    s,truth,meta,base,costs=reconstruct(seed,study)
    fitted=Counter(dict(meta['cancellation_action']));m=s.model;bank=CountBank(s,meta['bank']);h=s.k-fitted.total()
    inc=measure(base,bank.words,truth);inc.pop('action')
    row=dict(seed=seed,base=inc,h=h,costs=costs,arms={})
    if not fitted:
        row['arms']={k:inc for k in ('exchange','no_restore','ordinary')};return row
    tick=time.perf_counter();qs,info=queries(s,bank,fitted,meta['terminal_queries'])
    row['search_seconds']=time.perf_counter()-tick;row['selected']=info
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096);assert (m.code.information==code.information).all()
    cache={}
    for k,(p,llr) in qs.items():
        hs=hashlib.sha256(llr.tobytes()).hexdigest();key=(p,hs)
        if key not in cache:
            tick=time.perf_counter();out,words,ids=issue(s,bank,fitted,(p,llr),code)
            val=measure(out,words,truth);val.pop('action')
            cache[key]=dict(**val,ids=ids,query_seconds=time.perf_counter()-tick,pattern=p,hash=hs)
        row['arms'][k]=cache[key]
    row['donor_excess']=fitted[info['donor']]>truth[info['donor']]
    row['recipient_missing']=sum(c for w,c in (truth-fitted).items() if m.split(w)[0]==info['recipient'] and w not in bank.words)
    return row


def summary(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))]
    def val(r,a):return r['base'] if a=='base' else r['arms'][a]
    totals={a:{k:sum(val(r,a)[k] for r in rows) for k in ('misses','false','floor')} for a in ['base','exchange','ordinary','no_restore']}
    pairs={}
    for a in ['base','no_restore','ordinary']:
        d=[val(r,a)['misses']-val(r,'exchange')['misses'] for r in rows]
        f=totals['exchange']['false']-totals[a]['false']
        pairs[a]=dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),leave_best=sum(d)-max([0]+d),
                      worst=-min([0]+d),false_extra=f,passes=sum(x>0 for x in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
    return dict(frames=len(rows),totals=totals,pairs=pairs,
                wrong_donor=sum(r.get('donor_excess',0) for r in rows),true_recipient=sum(bool(r.get('recipient_missing')) for r in rows),
                true_both=sum(r.get('donor_excess',False) and bool(r.get('recipient_missing')) for r in rows),
                search_seconds=sum(r.get('search_seconds',0.) for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);p.add_argument('mode',choices=['prepare','run','summarize'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);args=p.parse_args()
    out=OUT/f'exchange_{args.panel}';src=[Path(__file__),*(Path(__file__).with_name(f'innovation_{a}') for a in
                                          ['exchange.py','exchange_design.md','trial.py','dual.py'])]
    hashes={p.name:hp(p) for p in src}
    if args.mode=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(seeds=list(PANELS[args.panel]),sources=hashes,finite=finite()))
    elif args.mode=='run':
        assert hashes==json.loads((out/'freeze.json').read_bytes())['sources']
        for seed in list(PANELS[args.panel])[args.worker::args.workers]:
            path=out/f'frame_{seed}.json'
            if path.exists():raise FileExistsError(path)
            write(path,case(seed,args.panel));print(seed,flush=True)
    else:print(json.dumps(summary(out),indent=2))
