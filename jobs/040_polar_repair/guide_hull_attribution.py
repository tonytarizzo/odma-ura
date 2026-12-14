"""Attribute the second constrained pass to unanimous input bits and noncoordinate affine relations."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import legal_hull_scl as engine
import legal_repair as parent
from baselines.polar import PolarCode,append_crc
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import integer
from rollback_frames import geometry,make_frame

ORIGINAL=engine.equations
ARMS=('crc','coordinate','hull')


def build(code,paths):
    fixed=np.flatnonzero(np.all(paths==paths[0],axis=0))
    n=code.k
    crc=ORIGINAL(code)
    rows=np.zeros((len(crc)+len(fixed),n+1),np.uint8)
    for i,(j,(lhs,rhs)) in enumerate(crc.items()):
        rows[i,j]=1
        rows[i,lhs]=1
        rows[i,-1]=rhs
    indices=len(crc)+np.arange(len(fixed))
    rows[indices,fixed]=1
    rows[indices,-1]=paths[0,fixed]
    a,pivots=engine.eliminate(rows,range(n-1,-1,-1))
    if a[len(pivots):,-1].any(): return None
    return {j:(np.flatnonzero(a[i,:j]),int(a[i,-1])) for i,j in enumerate(pivots)}


def finite():
    rng=np.random.default_rng(52343)
    code=PolarCode(4,16,8,16)
    payload=np.array(list(itertools.product((0,1),repeat=4)),np.uint8)
    valid=append_crc(payload,8); x=code.encode(payload)
    cases=Counter()
    for i in range(64):
        if i%4==0:
            a=rng.integers(2,size=12,dtype=np.uint8); fixed=rng.integers(2,size=12).astype(bool)
            paths=np.repeat(a[None],1+int((~fixed).sum()),axis=0)
            paths[1:]^=np.eye(12,dtype=np.uint8)[~fixed]
        else:
            paths=rng.integers(2,size=(1+i%11,12),dtype=np.uint8)
            paths[0]=valid[i%16]
        fixed=np.all(paths==paths[0],axis=0)
        keep=np.flatnonzero(np.all(valid[:,fixed]==paths[0,fixed],axis=1))
        llr=rng.normal(size=16)
        metric=np.logaddexp(0.,(2*x.astype(float)-1)*llr).sum(axis=1)
        coordrules=build(code,paths); fullrules=ORIGINAL(code,paths)
        c,cm,_=engine.constrained(code,llr,coordrules,16); h,_,_=engine.constrained(code,llr,fullrules,16)
        observed=[integer(p) for p in c]; oracle=sorted(keep,key=metric.__getitem__)
        assert observed==oracle and set(map(integer,h))<=set(observed)
        np.testing.assert_allclose(cm,metric[oracle],atol=1e-12)
        equal=len(h)==len(c)
        assert equal==((fullrules is None and coordrules is None) or
            (coordrules is not None and fullrules is not None and len(coordrules)==len(fullrules)))
        cases['equal' if equal else 'strict']+=1
    assert min(cases['equal'],cases['strict'])>0
    return dict(cases)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def physical(seed,data,old,arch):
    s,labels=make_frame(geometry(seed)[0],seed,0)
    assert labels==data['labels'] and parent.input_snapshot(s)==data['input_snapshot']
    assert parent.input_snapshot(s)['arrays']==arch['physical_array_digests']
    fit=Counter(dict(old['cancellation_action'])); prev=set(old['bank'])
    bank=CountBank(s,prev); raw=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(raw[s.model.positions]).sum(axis=1)))
    llr,_=cavity_query(s,fit,raw,p)
    assert p==arch['pattern'] and hashlib.sha256(llr.tobytes()).hexdigest()==arch['query_sha256']
    m=s.model
    inner=PolarCode(m.code.k,m.code.n,0,128)
    assert np.array_equal(inner.information,m.code.information)
    paths,_=inner.decode_list(llr)
    valid=parent.syndrome(paths,m.b,m.code.crc_bits)==0
    narrow=[m.word(p,v[:m.b]) for v in paths[valid]]
    assert narrow==arch['arms']['ordinary128']['ids']
    _,pivots=engine.eliminate(paths^paths[0],range(m.code.k))
    fixed=np.all(paths==paths[0],axis=0)
    result=dict(seed=seed,eligible=True,source=arch['physical_array_digests']['y'] if 'y' in arch['physical_array_digests'] else arch['query_sha256'],
                llr=arch['query_sha256'],inner_sha256=hashlib.sha256(paths.tobytes()).hexdigest(),fixed=int(fixed.sum()),
                fixed_payload=int(fixed[:m.b].sum()),fixed_crc=int(fixed[m.b:].sum()),rank_before_crc=len(pivots),
                noncoordinate_before=int((~fixed).sum())-len(pivots),arms={})
    missing=set(arch['missing']); truth=Counter(labels)
    for name in ARMS:
        t=time.perf_counter()
        if name=='coordinate':
            with patch.object(engine,'equations',build):
                proposal=engine.query(s,p,llr,paths,True)
        else:
            proposal=engine.query(s,p,llr,paths,name=='hull')
            stored=arch['proposals'][name]
            assert all(proposal[k]==stored[k] for k in ('ids','accepted','best','dimension','first_forced','stats'))
        sec=time.perf_counter()-t
        bank=CountBank(s,prev)
        add,_=bank.extend(narrow+proposal['accepted'])
        counts,stats=bank.refit(fit) if add else (fit,None)
        assert stats is None or stats['converged']
        out,_=support_completion(s,counts,bank.words)
        if name!='coordinate':
            assert dict(out)==dict(arch['arms'][name]['action'])
        entry=dict(**parent.metrics(out,truth),action=sorted(out.items()),dimension=proposal['dimension'],ids=proposal['ids'],
            accepted=proposal['accepted'],chosen_true=len(set(proposal['accepted'])&missing),new_false=len(set(add)-truth.keys()),
            pool_true=len(set(proposal['ids'])&missing),query_seconds=sec,rules_seconds=proposal['rules_seconds'])
        result['arms'][name]=entry
    h,q=(result['arms'][n] for n in ('hull','coordinate'))
    equal=h['dimension']==q['dimension']
    if equal:
        assert h['ids']==q['ids'] and h['action']==q['action']
    assert h['dimension'] is None or (q['dimension'] is not None and h['dimension']<=q['dimension'])
    result.update(equal_support=equal,extra_rank_after=q['dimension']-h['dimension'] if h['dimension'] is not None else None)
    return result


def main(out):
    tests=finite()
    ref=parent.BASE.parents[1]/'results/dec35_repair_study/legal/hull_scl'
    directory=parent.BASE/'count_growth/main'
    out.mkdir(parents=True,exist_ok=False)
    (out/'freeze.json').write_text(json.dumps(dict(finite=tests,files={p.name:sha(p) for p in
        (Path(__file__),Path(__file__).with_name('guide_hull_attribution_design.md'),Path(engine.__file__))})))
    rows=[]
    for seed in range(7101,7229):
        dp=directory/f'frame_{seed}.json'; ap=ref/dp.name
        data,arch=read(dp),read(ap); old=data['arms']['count_growth']
        if sum(n for _,n in old['cancellation_action'])==99:
            assert arch['eligible']
            r=physical(seed,data,old,arch)
        else:
            assert not arch['eligible']
            metrics=parent.metrics(Counter(dict(old['action'])),Counter(data['labels']))
            assert metrics==arch['base']
            r=dict(seed=seed,eligible=False,arms={n:metrics for n in ARMS})
        r.update(source_frame_sha256=sha(dp),control_frame_sha256=sha(ap))
        (out/dp.name).write_text(json.dumps(r,separators=(',',':')))
        rows.append(r)
    elig=[r for r in rows if r['eligible']]
    def hist(k):
        return dict(Counter(str(r[k]) for r in elig))
    summary=dict(finite=tests,eligible=len(elig),frames=len(rows),unanimous=hist('fixed'),unanimous_payload=hist('fixed_payload'),
        unanimous_crc=hist('fixed_crc'),extra_rank_before=hist('noncoordinate_before'),extra_rank_after=hist('extra_rank_after'),
        support_equal=sum(r['equal_support'] for r in elig),totals={})
    for n in ARMS:
        arm=lambda r:r['arms'][n]
        summary['totals'][n]=dict(misses=sum(arm(r)['misses'] for r in rows),false=sum(arm(r)['false'] for r in rows),
            returned=sum(len(arm(r)['ids']) for r in elig),accepted=sum(len(arm(r)['accepted']) for r in elig),
            **{k:sum(arm(r)[k] for r in elig) for k in ('chosen_true','new_false','pool_true','query_seconds','rules_seconds')},
            empty_sections=sum(arm(r)['dimension'] is None for r in elig))
    triples=Counter()
    for r in elig:
        c,q,h=[r['arms'][n]['misses'] for n in ARMS]
        triples[str((c-q,c-h))]+=1
    summary['frame_savings_coordinate_and_full_over_crc']=dict(triples)
    for k in ('ids','accepted','action'):
        summary[f'coordinate_and_full_same_{k}']=sum(r['arms']['hull'][k]==r['arms']['coordinate'][k] for r in elig)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.out: main(args.out)
    else: print(finite())
