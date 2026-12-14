"""Test the observation-derived affine hull against both ordinary and CRC-only terminal list searches."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import legal_hull as hull
import legal_repair as parent
from legal_hull_scl import constrained,equations,query
from baselines.polar import PolarCode,append_crc
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import integer
from rollback_frames import geometry,make_frame


def finite():
    rng=np.random.default_rng(238059)
    b,c=4,8
    model=PolarCode(b,16,c,16)
    words=np.array(list(itertools.product((0,1),repeat=b)),np.uint8)
    data=append_crc(words,c)
    for i in range(60):
        paths=rng.integers(2,size=(1+i%14,12),dtype=np.uint8)
        if i%3:
            paths[0]=data[i%16]
        a,d,dim=hull.profile(paths,b,c)
        want=[integer(x[:b]) for x in data if hull.reduce_int(integer(x)^a,d)==0]
        rules=equations(model,paths)
        assert dim==(None if rules is None else b+c-len(rules))
        llr=rng.normal(size=16)
        for checks,expected in ((rules,want),(equations(model),list(range(16)))):
            got,metrics,stats=constrained(model,llr,checks,16)
            signs=1.-2*model.encode(words).astype(float)
            full=np.logaddexp(0.,-signs*llr).sum(axis=1)
            order=sorted(expected,key=full.__getitem__)
            assert [integer(x) for x in got]==order
            np.testing.assert_allclose(metrics,full[order],atol=1e-12)
    raw=PolarCode(12,16,0,8)
    for i in range(10):
        llr=rng.normal(size=16)
        got,metric,_=constrained(raw,llr,{},8)
        ref,m=raw.decode_list(llr)
        assert np.array_equal(got,ref) and np.array_equal(metric,m)
    return dict(affine_and_crc_exact_lists=120,unrestricted_ordinary_order=10)


NAMES=('ordinary128','ordinary256','wide','crc','hull','wide_crc','wide_hull')


def frame(s,old,labels,reference=None):
    truth=Counter(labels)
    fit=Counter(dict(old['cancellation_action']))
    out0=Counter(dict(old['action']))
    ids0=set(old['bank'])
    base=parent.metrics(out0,truth)
    if fit.total()!=s.k-1:
        return dict(eligible=False,base=base)
    tic=time.perf_counter()
    bank=CountBank(s,ids0)
    raw=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(raw[s.model.positions]).sum(axis=1)))
    llr,_=cavity_query(s,fit,raw,p)
    times=dict(setup=time.perf_counter()-tic)
    tic=time.perf_counter()
    inner=PolarCode(s.model.code.k,s.model.code.n,0,128)
    assert np.array_equal(inner.information,s.model.code.information)
    paths,_=inner.decode_list(llr)
    valid=parent.syndrome(paths,s.model.b,s.model.code.crc_bits)==0
    narrow=[s.model.word(p,v[:s.model.b]) for v in paths[valid]]
    times['raw128']=time.perf_counter()-tic
    ids={}
    for name,width in [('ordinary128',128),('ordinary256',256),('wide',4096)]:
        tic=time.perf_counter()
        code=PolarCode(s.model.b,s.model.code.n,s.model.code.crc_bits,width)
        found,_=code.decode_list(llr)
        ids[name]=[s.model.word(p,x) for x in found]
        times[name]=time.perf_counter()-tic
    assert ids['ordinary128']==narrow
    proposals={}
    for key in ('crc','hull'):
        tic=time.perf_counter()
        proposals[key]=query(s,p,llr,paths,key=='hull')
        times[key]=time.perf_counter()-tic
        ids[key]=narrow+proposals[key]['accepted']
        ids['wide_'+key]=ids['wide']+proposals[key]['accepted']
    actual=parent.input_snapshot(s)['arrays']
    if reference:
        hist,section=reference
        assert p==hist['pattern'] and ids['wide']==hist['arms']['wide']['ids'] and proposals['hull']['dimension']==section['dimension']
        assert set(proposals['hull']['ids']).intersection(hist['missing'])<=set(section['oracle_new'])|set(narrow)
    arms={}
    for name,ids_here in ids.items():
        tic=time.perf_counter()
        work=CountBank(s,ids0)
        new,_=work.extend(ids_here)
        counts,trace=work.refit(fit) if new else (fit,None)
        assert not trace or trace['converged']
        out,_=support_completion(s,counts,work.words)
        times[name+'_post']=time.perf_counter()-tic
        arms[name]=dict(ids=ids_here,action=sorted(out.items()),new_true=sorted(set(new)&truth.keys()),
                        new_false=sorted(set(new)-truth.keys()),**parent.metrics(out,truth))
    if reference:
        assert Counter(dict(arms['wide']['action']))==Counter(dict(hist['arms']['wide']['action']))
    missing={w for w in truth if w not in ids0 and w>>s.model.b==p}
    return dict(eligible=True,base=base,pattern=p,missing=sorted(missing),proposals=proposals,arms=arms,times=times,
                physical_array_digests=actual,query_sha256=hashlib.sha256(llr.tobytes()).hexdigest())


def summary(rows):
    totals={a:Counter() for a in NAMES}
    times=Counter(); pools={k:Counter() for k in ('hull','crc')}
    for row in rows:
        for n in NAMES:
            m=row['arms'][n] if row['eligible'] else row['base']
            totals[n].update({k:m[k] for k in ('misses','false')})
        if row['eligible']:
            times.update(row['times'])
            for k in pools:
                pool=set(row['proposals'][k]['ids']);miss=set(row['missing'])
                pools[k].update(total=len(pool),missing_covered=len(pool&miss),beyond_wide=len((pool&miss)-set(row['arms']['wide']['ids'])),
                              chosen_true=len(set(row['proposals'][k]['accepted'])&miss),chosen_false=len(row['arms'][k]['new_false']))
    def contrast(a,b):
        gains=[r['arms'][b]['misses']-r['arms'][a]['misses'] if r['eligible'] else 0 for r in rows]
        gain=sum(gains);win=sum(g>0 for g in gains);false=totals[a]['false']-totals[b]['false']
        return dict(gain=gain,win=win,loss=sum(g<0 for g in gains),leave_best=gain-max([0]+gains),
                    additional_false=false,pass_gate=gain>=2 and win>=2 and gain>max(gains) and false<=gain)
    contrasts={f'{a}_vs_{b}':contrast(a,b) for a,b in [('wide_hull','wide'),('wide_hull','wide_crc'),('hull','ordinary256'),('hull','crc')]}
    half=(times['raw128']+times['hull'])/times['wide']
    return dict(frames=len(rows),eligible=sum(r['eligible'] for r in rows),totals=totals,pools=pools,contrasts=contrasts,times=times,
                constrained_to_wide_query_time=half,accuracy_gate=all(v['pass_gate'] for k,v in contrasts.items() if k.startswith('wide_')),
                intermediate_gate=half<=.5 and all(v['pass_gate'] for k,v in contrasts.items() if k.startswith('hull_')))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--reference',type=Path)
    args=ap.parse_args()
    checks=finite()
    if not args.out:
        print(checks);return
    args.out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),Path(__file__).with_name('legal_hull_scl.py'),Path(__file__).with_name('legal_hull_scl_design.md')]
    (args.out/'freeze.json').write_text(json.dumps(dict(finite=checks,sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})))
    sections={r['seed']:r for r in json.loads((args.reference/'hull.json').read_bytes())['rows']}
    rows=[]
    for seed in parent.SEEDS:
        prev=json.loads((parent.BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
        old=prev['arms']['count_growth']
        if sum(c for w,c in old['cancellation_action'])==99:
            s,labels=make_frame(geometry(seed)[0],seed,0)
            assert labels==prev['labels'] and parent.input_snapshot(s)==prev['input_snapshot']
            hist=json.loads((args.reference/'development'/f'frame_{seed}.json').read_bytes())
            row=frame(s,old,labels,(hist,sections[seed]))
        else:
            row=dict(eligible=False,base=parent.metrics(Counter(dict(old['action'])),Counter(prev['labels'])))
        row['seed']=seed
        (args.out/f'frame_{seed}.json').write_text(json.dumps(row,allow_nan=False))
        rows.append(row)
    result=summary(rows)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result))

if __name__=='__main__':
    main()
