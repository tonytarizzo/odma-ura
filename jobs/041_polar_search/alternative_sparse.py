"""Budgeted CRC syndrome joins for length-one, three and five affine survivor combinations."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from alternative_receiver import inner,context
from alternative_development import BASE,HISTORY,ROOT
from legal_repair import syndrome,metrics,input_snapshot
from rollback_frames import geometry,make_frame
from baselines.polar import PolarCode,append_crc
from framework.polar_tractable import bits


@lru_cache(maxsize=8)
def patterns(n):
    return tuple(np.array(list(combinations(range(n),k)),dtype=np.int16).reshape(-1,k) for k in (2,3))


def wordbytes(x):
    return [int.from_bytes(row.tobytes(),'big') for row in np.packbits(x,axis=1)]


def prepare(paths,b,c):
    checks=syndrome(paths,b,c)
    pairs,triples=patterns(len(paths))
    ps=checks[pairs[:,0]]^checks[pairs[:,1]]
    ts=checks[triples[:,0]]^checks[triples[:,1]]^checks[triples[:,2]]
    scale=len(paths)+1
    composite=ps.astype(np.int64)*scale+pairs[:,0]
    order=np.argsort(composite,kind='stable')
    sorted_codes=composite[order]
    lo=np.searchsorted(sorted_codes,ts.astype(np.int64)*scale+triples[:,2]+1)
    hi=np.searchsorted(sorted_codes,(ts.astype(np.int64)+1)*scale)
    sizes=hi-lo
    counts=[int((checks==0).sum()),int((ts==0).sum()),int(sizes.sum())]
    return checks,ts,order,lo,sizes,counts


def lengths(paths,targets):
    words=wordbytes(paths)
    single=set(words)
    pairs={a^b for a,b in combinations(words,2)}
    triples={a^b^c for a,b,c in combinations(words,3)}
    def least(t):
        if t in single: return 1
        if t in triples: return 3
        return 5 if any(t^p in triples for p in pairs) else None
    return [least(t) for t in wordbytes(targets)]


def materialize(paths,b,c,cap):
    checks,ts,order,lo,sizes,count=prepare(paths,b,c)
    if sum(count)>cap: return np.empty((0,b),np.uint8),count
    words=wordbytes(paths)
    pairs,triples=patterns(len(paths))
    allowed={words[i] for i in np.flatnonzero(checks==0)}
    for group in np.flatnonzero((ts==0)|(sizes>0)):
        i,j,k=triples[group]; triple=words[i]^words[j]^words[k]
        if ts[group]==0: allowed.add(triple)
        for z in order[lo[group]:lo[group]+sizes[group]]:
            a,d=pairs[z];allowed.add(triple^words[a]^words[d])
    nbytes=(b+c+7)//8
    buf=b''.join(w.to_bytes(nbytes,'big') for w in sorted(allowed))
    data=np.unpackbits(np.frombuffer(buf,dtype=np.uint8).reshape(-1,nbytes),axis=1)[:,:b+c]
    assert not np.any(syndrome(data,b,c))
    return data[:,:b],count


def finite():
    code=PolarCode(4,16,4,8)
    rng=np.random.default_rng(413973)
    for sample in range(32):
        rows=rng.choice(256,size=5+sample%8,replace=False)
        paths=((rows[:,None]>>np.arange(7,-1,-1))&1).astype(np.uint8)
        target=append_crc(np.array(list(product((0,1),repeat=4)),np.uint8),4)
        words=wordbytes(paths);targets=wordbytes(target)
        table={}; counts=Counter()
        for k in (1,3,5):
            for terms in combinations(words,k):
                w=0
                for z in terms: w^=z
                if w in targets:
                    table.setdefault(w,k);counts[k]+=1
        got,count=materialize(paths,4,4,100000)
        assert count==[counts[k] for k in (1,3,5)]
        assert set(wordbytes(append_crc(got,4)))==set(table)
        assert lengths(paths,target)==[table.get(t) for t in targets]
    return 32


def audit(out):
    out.mkdir(parents=True,exist_ok=False); finite_checks=finite()
    here=Path(__file__).parent
    (out/'freeze.json').write_text(json.dumps({n:hashlib.sha256((here/n).read_bytes()).hexdigest()
        for n in ('alternative_sparse.py','alternative_sparse_design.md','alternative_receiver.py')}))
    rows=[]
    for seed in range(7101,7229):
        file=f'frame_{seed}.json'
        d=json.loads((BASE/'count_growth/main'/file).read_bytes())
        ref=json.loads((HISTORY/'hull_scl'/file).read_bytes())
        old=d['arms']['count_growth'];truth=Counter(d['labels'])
        floor=metrics(Counter(dict(old['action'])),truth)['misses']
        r=dict(seed=seed,eligible=ref['eligible'],ideal_floor=floor)
        if ref['eligible']:
            s,labels=make_frame(geometry(seed)[0],seed,0)
            assert labels==d['labels'] and input_snapshot(s)==d['input_snapshot']
            p,llr,_=context(s,old); paths,narrow=inner(s,p,llr)
            assert ref['query_sha256']==hashlib.sha256(llr.tobytes()).hexdigest() and p==ref['pattern']
            assert narrow==ref['arms']['ordinary128']['ids']
            obs=sorted(ref['missing'])
            if obs:
                want=append_crc(np.array([bits(w%(1<<87),87) for w in obs]),16)
                lens=lengths(paths,want)
            else: lens=[]
            tick=time.perf_counter()
            *_,count=prepare(paths,87,16); sec=time.perf_counter()-tick
            paid=sum(count)<=131072
            new={w for w,k in zip(obs,lens,strict=True) if k is not None and (paid or k==1)}
            bank=set(old['bank'])|new
            r.update(ideal_floor=sum(n for w,n in truth.items() if w not in bank),targets=obs,odd_lengths=lens,legal_combinations=count,
                     source_sha256=ref['query_sha256'],join_index_seconds=sec,affordable=paid,covered=sorted(new),
                     outside_wide=sorted(new-set(ref['arms']['wide']['ids'])),outside_hull=sorted(new-set(ref['arms']['hull']['ids'])))
        rows.append(r)
        (out/file).write_text(json.dumps(r))
    elig=[r for r in rows if r['eligible']]
    wide=sum(bool(r['outside_wide']) for r in elig)
    floor=sum(r['ideal_floor'] for r in rows)
    controls=json.loads((ROOT/'results/dec35_search_study/alternative/development/summary.json').read_bytes())['totals']
    result=dict(finite=finite_checks,frames=len(rows),eligible=len(elig),cap_frames=sum(not r['affordable'] for r in elig),
        lengths=dict(Counter(str(v) for r in elig for v in r['odd_lengths'])),reached=sum(len(r['covered']) for r in elig),
        outside_hull=sum(len(r['outside_hull']) for r in elig),wide_exclusive_frames=wide,
        ideal_misses=floor,passes=wide>=2 or all(floor<=controls[k]['misses'] for k in ('ordinary512','scl_hull')))
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.out: audit(args.out)
    else: print(finite())
