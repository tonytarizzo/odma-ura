"""Replay verified terminal two-raw inputs to test normalized dual partitions and equal-paid controls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from innovation_dual import (ROOT, CountBank, PolarCode, added, components, occupied_choices, query, raw_choices, support_completion,
                             two_raw)
from innovation_finite import finite
from provisional_allocate_trial import original
from provisional_trial import geometry, hp, input_snapshot, make_frame, measure

PANELS={'development':range(7101,7229),'disjoint':range(7501,7629),'fresh':range(987001,987129)}
ARMS=('magnitude','folded','raw_dual','rate','occ_dual','weak','rate_gate','dual_gate','rate_weak','dual_weak')
OUT=ROOT/'results/dec42_study/innovation'
STUDY=ROOT/'results/dec35_search_study/provisional'


def write(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('x') as out:json.dump(obj,out,separators=(',',':'))
    tmp.replace(path)


def reconstruct(seed,study):
    if study=='fresh':
        m,_=geometry(seed);s,labels=make_frame(m,seed,0)
        t=time.perf_counter();base,meta=two_raw(s);common=time.perf_counter()-t
        return s,Counter(labels),meta,base,dict(base_seconds=common)
    s,truth,prior,base,_,costs=original(seed,study)
    src=STUDY/f'allocation_{study}'/f'frame_{seed}.json'
    hist=json.loads(src.read_bytes())
    assert hist['input']==input_snapshot(s) and dict(hist['truth'])==dict(truth)
    fitted=Counter(dict(prior['cancellation_action']));bank=CountBank(s,prior['bank']);queries=[]
    if fitted and fitted.total()<s.k:
        first,second=hist['first'],hist['second']['raw']
        queries=[first,second]
        for i,x in enumerate(queries):
            from innovation_dual import cavity_query
            raw=s.y-bank.matrix@bank.vector(fitted)
            llr,_=cavity_query(s,fitted,raw,x['pattern'])
            assert hashlib.sha256(llr.tobytes()).hexdigest()==x['llr_sha256']
            fitted=added(bank,fitted,x['ids'])
            if not i:assert dict(hist['intermediate'])==fitted
        base,_=support_completion(s,fitted,bank.words)
    assert dict(base)==dict(hist['arms']['raw']['action'])
    meta=dict(complete=True,bank=bank.words,cancellation_action=sorted(fitted.items()),terminal_queries=queries)
    return s,truth,meta,base,dict(**costs,prefix_source=hp(src),two_raw_extra=hist['arms']['raw']['seconds'])


def make(seed,panel):
    s,truth,meta,base,costs=reconstruct(seed,panel)
    m=s.model;bank=CountBank(s,meta['bank']);fitted=Counter(dict(meta['cancellation_action']))
    previous=[(x['pattern'],x['llr_sha256']) for x in meta['terminal_queries']]
    raw=s.y-bank.matrix@bank.vector(fitted);h=s.k-fitted.total()
    start=time.perf_counter();struct=components(tuple(m.keys));setup=time.perf_counter()-start
    assert struct['rank']==319 and sorted((len(ix),len(w)) for ix,w in struct['blocks'])==[(7,16)]+[(8,32)]*63
    sizes=dict(rank=struct['rank'],fixed=len(struct['fixed']),blocks=len(struct['blocks']))
    choices={};diagnostics={}
    if h:
        ch,diagnostics['raw']=raw_choices(s,fitted,raw,struct,previous);choices.update(ch)
    if fitted:
        ch,diagnostics['occupied']=occupied_choices(s,bank,fitted,raw,struct);choices.update(ch)
        for name,score,kind in [('rate_gate','rate_max','rate'),('dual_gate','dual_max','occ_dual'),
                                ('rate_weak','rate_max','weak'),('dual_weak','dual_max','weak')]:
            if diagnostics['occupied'][score]>=0.:choices[name]=ch[kind]
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    assert (m.code.information==code.information).all()
    outputs={};calls={}
    for dest in dict.fromkeys(choices.values()):
        start=time.perf_counter()
        out,words,trace=query(s,bank.words,fitted,raw,code,dest)
        metric=measure(out,words,truth);trace.pop('fit')
        key=str(dest);calls[key]=dict(**trace,seconds=time.perf_counter()-start)
        outputs[dest]={k:v for k,v in metric.items() if k!='action'}
    metrics=measure(base,bank.words,truth);inc={k:v for k,v in metrics.items() if k!='action'}
    return dict(seed=seed,h=h,base=inc,arms={k:outputs.get(choices.get(k),inc) for k in ARMS},chosen=choices,
                distinct=calls,costs=costs,struct=sizes,construction_seconds=setup,diagnostics=diagnostics,
                fitted_false=(fitted-truth).total(),fitted_miss=(truth-fitted).total())


def compare(rows,a,b):
    inc=lambda r,k:r['base'] if k=='base' else r['arms'][k]
    d=[inc(r,a)['misses']-inc(r,b)['misses'] for r in rows]
    fg=sum(inc(r,b)['false']-inc(r,a)['false'] for r in rows)
    return dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),false_extra=fg,
                leave_best=sum(d)-max([0]+d),worst_loss=-min([0]+d),passes=sum(x>0 for x in d)>=2 and
                sum(d)>max([0]+d) and min(d)>=-2 and fg<=sum(d))


def summarize(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))];totals={}
    for a in ('base',*ARMS):
        obj=[r['base'] if a=='base' else r['arms'][a] for r in rows]
        totals[a]={k:sum(v[k] for v in obj) for k in ['misses','false','floor']}
    pairs={}
    for b,ctl in [('raw_dual',['folded','magnitude','base']),('folded',['magnitude','base']),('magnitude',['base']),
                  ('occ_dual',['rate','weak','base']),('dual_gate',['rate_gate','dual_weak','base']),
                  ('rate_gate',['rate_weak','base']),('weak',['base']),('rate',['base'])]:
        for a in ctl:pairs[f'{a}/{b}']=compare(rows,a,b)
    return dict(frames=len(rows),totals=totals,pairs=pairs,calls={a:sum(a in r['chosen'] for r in rows) for a in ARMS},
                raw_route_diff=sum(r['chosen'].get('raw_dual')!=r['chosen'].get('folded') for r in rows),
                occ_route_diff=sum(r['chosen'].get('occ_dual')!=r['chosen'].get('rate') for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',choices=PANELS);p.add_argument('mode',choices=['prepare','run','summarize'])
    p.add_argument('--start',type=int);p.add_argument('--end',type=int);p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1);args=p.parse_args()
    out=OUT/args.study;src=[Path(__file__),*(Path(__file__).with_name(f'innovation_{p}') for p in ['finite.py','dual.py','design.md'])]
    hashes={p.name:hp(p) for p in src}
    if args.mode=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,seeds=list(PANELS[args.study]),finite=finite()))
    elif args.mode=='run':
        assert json.loads((out/'freeze.json').read_bytes())['sources']==hashes
        for seed in list(PANELS[args.study])[args.worker::args.workers]:
            if args.start and seed<args.start or args.end and seed>args.end:continue
            save=out/f'frame_{seed}.json'
            if save.exists():raise FileExistsError(save)
            write(save,make(seed,args.study))
            print(seed,flush=True)
    else:print(json.dumps(summarize(out),indent=2))
