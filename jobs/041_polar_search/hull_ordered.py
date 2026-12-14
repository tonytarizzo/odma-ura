"""Bounded coverage for exact weighted basis-error order on two receiver-defined physical sections."""

import argparse
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import time
import numpy as np

from hull_history import ROOT
from hull_search import feasible,equations,raw
from alternative_join import parameterize,projected
from baselines.polar import PolarCode,append_crc
from legal_repair import SEEDS
from framework.polar_tractable import integer

JOB=Path(__file__).resolve().parent


def errors(weights,limit):
    w=np.array(weights,float);order=np.argsort(w,kind='stable')
    masks=[0];costs=[0.]
    if not len(w):return masks,costs,None
    heap=[(float(w[order[0]]),1<<int(order[0]),0)]
    while heap and len(masks)<limit:
        v,mask,i=heapq.heappop(heap);masks.append(mask);costs.append(v)
        if i+1==len(w):continue
        a,b=int(order[i]),int(order[i+1])
        heapq.heappush(heap,(v+float(w[b]),mask|(1<<b),i+1))
        heapq.heappush(heap,(v+float(w[b]-w[a]),(mask^(1<<a))|(1<<b),i+1))
    return masks,costs,(heap[0][0] if heap else None)


def mask_at(proj,z):
    """Return basis hard-error mask and full weighted regret for an existing feasible section point."""
    target=sum(int(b)<<i for i,b in enumerate(z))
    value=np.array([(g&target).bit_count()%2 for g in proj['keys']],np.uint8)
    diff=(value!=(proj['fields']<0))
    return sum(int(v)<<i for i,v in enumerate(diff[proj['sel']])),float(abs(proj['fields'])[diff].sum())


def finite():
    rng=np.random.default_rng(840304);count=0
    code=PolarCode(4,16,8,16)
    src=np.array(list(itertools.product((0,1),repeat=4)),np.uint8);dd=append_crc(src,8)
    for rep in range(54):
        weights=rng.uniform(.1,4,rep%10)
        if rep%3==0:weights=np.rint(weights)
        mask=list(range(1<<len(weights)))
        direct=np.array([sum(weights[i] for i in range(len(weights)) if x>>i&1) for x in mask])
        n=rng.integers(1,len(mask)+1);result,cost,nxt=errors(weights,n)
        assert len(set(result))==n and all(abs(direct[m]-v)<1e-11 for m,v in zip(result,cost,strict=True))
        np.testing.assert_allclose(np.sort(direct)[:n],cost,atol=1e-12)
        if nxt is not None:np.testing.assert_allclose(nxt,np.sort(direct)[n],atol=1e-12)
        pts=dd[rng.integers(0,16,max(2,rep%10))]
        rules=equations(code,pts);anchor,basis=parameterize(code,rules);proj=projected(code,anchor,basis,rng.normal(size=16),0)
        free=[j for j in range(code.k) if j not in rules];veclist=[]
        for x,info in zip(src,dd,strict=True):
            if feasible(info,rules):
                z=info[free];diag=mask_at(proj,z)
                assert np.array_equal(x,(z@basis)%2^anchor);veclist.append(diag)
        n=max(1,len(veclist)//2);m,c,f=errors(abs(proj['fields'][proj['sel']]),n)
        if f is not None:assert all(v+1e-11>=f for e,v in veclist if e not in m)
        count+=1
    return count


def investigate(code,llr,pts,candidates,targets):
    tic=time.perf_counter();rules=equations(code,pts)
    if rules is None:return dict(empty=True,covered=[],certifies_any=False)
    anchor,basis=parameterize(code,rules);proj=projected(code,anchor,basis,llr,0)
    masks,_,frontier=errors(abs(proj['fields'][proj['sel']]),4096)
    rank={m:i+1 for i,m in enumerate(masks)}
    free=[j for j in range(code.k) if j not in rules]
    build=time.perf_counter()-tic;covered=[];known=[]
    for target in sorted(set(targets)|set(candidates)):
        bits=np.array([int(b) for b in format(target%(1<<code.payload_bits),f'0{code.payload_bits}b')],np.uint8)
        word=append_crc(bits,code.crc_bits)
        if not feasible(word,rules):continue
        mask,regret=mask_at(proj,word[free])
        if target in targets and mask in rank:covered.append(dict(word=target,rank=rank[mask]))
        if target in candidates:known.append(regret)
    best=min(known) if known else None
    return dict(empty=False,d=len(free),first_omitted=frontier,known_best=best,covered=covered,build_seconds=build,
                certifies_any=best is not None and (frontier is None or best+1e-8<frontier),
                highest_returned_cost=None if frontier is None else frontier)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['inputs','chip','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[]
    files=[JOB/k for k in ['hull_ordered.py','hull_ordered_design.md','alternative_join.py','hull_search.py']]
    fixed={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (a.out/'freeze.json').write_text(json.dumps(dict(source=fixed,finite=finite()),indent=2))
    code=PolarCode(87,512,16,128);inner=PolarCode(103,512,0,128)
    for seed in SEEDS:
        name=f'frame_{seed}.json';r=json.loads((a.inputs/name).read_bytes());c=json.loads((a.chip/name).read_bytes())
        row=dict(seed=seed,eligible=r['eligible'])
        if r['eligible']:
            x=np.load(a.inputs/f'input_{seed}.npz');llr=x['now']
            assert hashlib.sha256(llr.tobytes()).hexdigest()==r['llr_sha256']==c['llr_sha256']
            tic=time.perf_counter();rawpts=inner.decode_list(llr)[0];narrow=time.perf_counter()-tic
            cand=set(c['read']['pools']['full']['ids']+c['read']['ordinary']['o4096']+c['read']['pools']['crc']['ids'])
            row.update(hull=investigate(code,llr,rawpts,cand,c['missing']),crc=investigate(code,llr,None,cand,c['missing']),
                       narrow_seconds=narrow,wide=c['read']['ordinary']['o4096'],ordinary512=c['read']['ordinary']['o512'],
                       narrow_full=c['read']['ordinary']['o128']+c['read']['pools']['full']['selected'])
        (a.out/name).write_text(json.dumps(row,allow_nan=False));rows.append(row)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in fixed.items())
    eligible=[r for r in rows if r['eligible']];result={}
    for key in ['hull','crc']:
        coverage={name:0 for name in ['wide','ordinary512','narrow_full']}
        for r in eligible:
            found={v['word'] for v in r[key]['covered']}
            for name in coverage:coverage[name]+=int(bool(found-set(r[name])))
        result[key]=dict(directly_covered=sum(len(r[key]['covered']) for r in eligible),
            frames_with_additional_true=coverage,feasible_existing_incumbents_beating_frontier=sum(r[key]['certifies_any'] for r in eligible),
            advance=(coverage['wide']>=2 or min(coverage['ordinary512'],coverage['narrow_full'])>=2))
    (a.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':
    main()
