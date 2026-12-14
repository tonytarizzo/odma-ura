"""Additional global raw placement investigation on identical cold-prefix reserve frames, when prior gates repeat."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from innovation_confirmation import SEEDS
from innovation_finish import finish
from innovation_trial import OUT,hp,measure,write
from provisional_trial import geometry,input_snapshot,make_frame


def case(source,selected):
    hist=json.loads(source.read_bytes());seed=hist['seed'];a=hist['prefix'];prior=hist['arms']
    base=dict(a['two_output']);fit=Counter(dict(a['two_fit']))
    meta=dict(complete=True,bank=a['two_bank'],cancellation_action=a['two_fit'],terminal_queries=a['queries'])
    conv='rate' if selected=='join' else 'rate_gate'
    row=dict(seed=seed,arms={},prefix=hp(source),original=prior['two_raw'],signed=prior[selected])
    if not a['two_fit'] or fit.total()==100:
        for mode in ('folded','magnitude','raw_dual','raw_repeat','raw_join'):row['arms'][mode]=dict(prior['two_raw'])
        row['arms']['combined']=dict(prior[selected]);row['arms']['conventional']=dict(prior[conv]);return row
    m,_=geometry(seed);s,labels=make_frame(m,seed,0)
    assert hist['observation']==input_snapshot(s);truth=Counter(labels)
    def paid(mode,counts,current,base_seconds):
        tick=time.perf_counter();out,extra=finish(s,counts,current,policy=mode);secs=time.perf_counter()-tick
        metric=measure(out,extra['bank'],truth);metric.pop('action')
        return out,extra,dict(**metric,seconds=base_seconds+secs,issued=extra['issued'])
    for mode in ('magnitude','folded','raw_dual','raw_repeat','raw_join'):
        out,extra,r=paid(mode,base,meta,prior['two_raw']['seconds']);row['arms'][mode]=r
        if mode=='folded':_,_,row['arms']['conventional']=paid(conv,out,extra,r['seconds'])
        if mode=='raw_join':_,_,row['arms']['combined']=paid(selected,out,extra,r['seconds'])
    return row


def results(path):
    rows=[json.loads(f.read_bytes()) for f in sorted(path.glob('frame_*.json'))];vals={}
    def score(r,a):return r[a] if a in ('original','signed') else r['arms'][a]
    for a in ('original','signed','magnitude','folded','raw_dual','raw_repeat','raw_join','conventional','combined'):
        vals[a]={k:sum(score(r,a)[k] for r in rows) for k in ('misses','false','seconds')}
    pairs={}
    for b,ctls in [('raw_join',['original','magnitude','folded','raw_dual','raw_repeat']),('combined',['signed','raw_join','conventional'])]:
        for c in ctls:
            d=[score(r,c)['misses']-score(r,b)['misses'] for r in rows];f=vals[b]['false']-vals[c]['false']
            pairs[c+'/'+b]=dict(saved=sum(d),better=sum(v>0 for v in d),worse=sum(v<0 for v in d),leave_best=sum(d)-max([0]+d),
                worst=-min([0]+d),false_extra=f,passes=sum(v>0 for v in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
    return dict(frames=len(rows),totals=vals,pairs=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','ready','summarize']);args=p.parse_args()
    source=OUT/'confirmation';out=OUT/'combined_confirmation'
    src=[Path(__file__),*(Path(__file__).with_name('innovation_'+s) for s in ['finish.py','join_raw.py','join_raw_design.md','join.py','dual.py'])]
    hashes={p.name:hp(p) for p in src}
    if args.task=='prepare':
        historical=[json.loads((OUT/f'join_raw_{p}'/'summary.json').read_bytes()) for p in ('development','disjoint')]
        if not all(all(x['pairs'][c+'/raw_join']['passes'] for c in ('raw_repeat','raw_dual','folded','magnitude','base')) for x in historical):
            raise RuntimeError('Joined placement score failed its historical gates')
        selected=json.loads((source/'freeze.json').read_bytes())['gates']['selected']
        if selected not in ('join','join_gate'):raise RuntimeError('Occupied join did not advance')
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,selected=selected,seeds=list(SEEDS)))
    elif args.task=='ready':
        freeze=json.loads((out/'freeze.json').read_bytes());assert freeze['sources']==hashes
        for seed in SEEDS:
            sourcefile=source/f'frame_{seed}.json';dest=out/sourcefile.name
            if sourcefile.exists() and not dest.exists():write(dest,case(sourcefile,freeze['selected']));print(seed,flush=True)
    else:print(json.dumps(results(out),indent=2))
