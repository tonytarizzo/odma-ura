"""Exact truth-assisted ceiling followed, when eligible, by blind 4096-parent suffix decoding."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np

from innovation_dual import CountBank, added, support_completion
from innovation_sector_trial import paid_input
from innovation_tail import actual,binary,finite,parent_bank
from innovation_trial import OUT,PANELS,STUDY,hp,reconstruct,write
from provisional_trial import BASE,measure


def context(seed,panel):
    s,truth,meta,base,_=reconstruct(seed,panel);fit=Counter(dict(meta['cancellation_action']))
    ref=json.loads((STUDY/f'allocation_{panel}'/f'frame_{seed}.json').read_bytes())
    if panel=='development':prior=json.loads((BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())['arms']['count_growth']
    else:prior=json.loads((BASE/'paper_position/terminal_local/main'/f'frame_{seed}.json').read_bytes())['baseline']
    qs=meta['terminal_queries'];q,llr=paid_input(s,prior,qs)
    which=max(i for i,x in enumerate(qs) if not x['ids'])
    h=ref['h'] if which==0 else ref['updated_h'];v=s.noise_var+max(h-1,0)/s.model.n
    return s,truth,meta,fit,q,llr,v


def record(seed,panel):
    row=json.loads((OUT/f'sector_{panel}'/f'frame_{seed}.json').read_bytes())
    if 'sector' not in row:return row,None
    return row,row['sector']


def ceiling(seed,panel):
    row,info=record(seed,panel)
    if not info or not info['truth_outside']:return dict(seed=seed,targets=[])
    s,truth,meta,fit,q,llr,v=context(seed,panel);assert q==info['pattern']
    t=actual();start=time.perf_counter();prefixes,sc=parent_bank(t.code,llr,t.length,4096);elapsed=time.perf_counter()-start
    assert len(prefixes)==4096
    scores=[];missing=[w for w in truth if s.model.split(w)[0]==q and w not in meta['bank']]
    assert set(missing)==set(info['truth_outside'])
    for w in missing:
        p=s.model.split(w)[1];data=np.array([(p>>i)&1 for i in range(86,-1,-1)],dtype=np.uint8)
        px=data[:t.prefix];target=data[t.prefix:]@t.gen[t.prefix:,-1,:]%2
        target_channel=t.collapse(px[None],llr)[0];hd=int(np.count_nonzero((target_channel<0)!=target))
        keep=np.flatnonzero((prefixes==px).all(axis=1))
        if len(keep):
            phase=px@t.gen[:t.prefix,-1,:]%2
            np.testing.assert_allclose(sc[keep[0]]*(1.-2*phase),target_channel,atol=2e-13)
        scores.append(dict(id=w,oracle_distance=hd,parent_retained=bool(len(keep)),parent_row=int(keep[0]) if len(keep) else None))
    return dict(seed=seed,targets=scores,parent_seconds=elapsed)


def blind(seed,panel):
    row,info=record(seed,panel);inc=row['base']
    if not info:return dict(seed=seed,arms={'radius0':inc,'radius3':inc},issued=False)
    s,truth,meta,fit,q,llr,v=context(seed,panel);t=actual()
    start=time.perf_counter();prefixes,sc=parent_bank(t.code,llr,t.length,4096);psecs=time.perf_counter()-start
    start=time.perf_counter();words,errors=t.search(prefixes,sc);hsecs=time.perf_counter()-start
    ids=[s.model.word(q,w) for w in words];amp=s.model.amplitudes[q]
    scores=(1.-2*t.code.encode(words))@llr*.5-(amp@amp)/(2*v)-s.model.B*math.log(2.) if len(words) else np.empty(0)
    result=dict(seed=seed,issued=True,parent_seconds=psecs,lookups_seconds=hsecs,parent_count=len(prefixes),
                all_candidates=ids,radii=errors.tolist(),contribution=scores.tolist(),arms={})
    for a,r in [('radius0',0),('radius3',3)]:
        valid=[w for w,d,score in zip(ids,errors,scores) if d<=r and score>0]
        b=CountBank(s,meta['bank']);new=added(b,fit,valid);out,_=support_completion(s,new,b.words)
        x=measure(out,b.words,truth);x.pop('action');result['arms'][a]=x
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','ceiling','blind']);p.add_argument('panel',choices=['development','disjoint'])
    args=p.parse_args();out=OUT/f'tail_{args.panel}';src=[Path(__file__),*(Path(__file__).with_name('innovation_'+p) for p in
                                              ['tail.py','tail_design.md','sector_trial.py','sector.py','dual.py'])]
    hashes={p.name:hp(p) for p in src};seeds=list(PANELS[args.panel])
    if args.task=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,seeds=seeds,finite=finite()))
    else:
        assert json.loads((out/'freeze.json').read_bytes())['sources']==hashes
        if args.task=='ceiling':
            rows=[ceiling(seed,args.panel) for seed in seeds];alltargets=[t for r in rows for t in r['targets']]
            passed=[r['seed'] for r in rows if any(t['oracle_distance']<=3 and t['parent_retained'] for t in r['targets'])]
            summary=dict(frames=len(rows),targets=len(alltargets),retained=sum(t['parent_retained'] for t in alltargets),
                         oracle_radius=sum(t['oracle_distance']<=3 for t in alltargets),
                         attainable_frames=passed,advance=len(passed)>=2)
            write(out/'ceiling.json',dict(summary=summary,rows=rows));print(summary,flush=True)
        else:
            if not json.loads((out/'ceiling.json').read_bytes())['summary']['advance']:raise RuntimeError('Two-frame ceiling failed')
            for seed in seeds:write(out/f'frame_{seed}.json',blind(seed,args.panel))
