"""Fit, rank and opportunity ceilings for a second nonduplicate occupied query."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time
from innovation_dual import CountBank,added,support_completion
from innovation_collective import finite,select
from innovation_trial import OUT,PANELS,hp,measure,reconstruct,write


def context(seed,panel):
    s,truth,meta,base,costs=reconstruct(seed,panel);fit=Counter(dict(meta['cancellation_action']));bank=CountBank(s,meta['bank'])
    j=json.loads((OUT/f'join_{panel}'/f'frame_{seed}.json').read_bytes());d=json.loads((OUT/panel/f'frame_{seed}.json').read_bytes())
    w,_=j['scores']['join'];q=s.model.split(w)[0];key=str((q,w))
    trace=j['calls'][key] if key in j['calls'] else d['distinct'][key]
    fit=added(bank,fit,trace['ids']);action,_=support_completion(s,fit,bank.words)
    check=measure(action,bank.words,truth)
    assert all(check[k]==j['arms']['join'][k] for k in ['misses','false','floor'])
    prev=defaultdict(set)
    for x in meta['terminal_queries']:prev[x['pattern']].add(x['llr_sha256'])
    prev[q].add(trace['llr'])
    return s,truth,bank,fit,action,prev


def ceiling(seed,panel):
    s,truth,b,fit,action,prev=context(seed,panel)
    missing={w for w in truth if w not in b.words};p={w>>87 for w in missing}
    holders=[w for w in fit if w>>87 in p]
    if not holders:return dict(seed=seed,fitted=False)
    start=time.perf_counter();pick=select(s,b,fit,s.y-b.matrix@b.vector(fit),prev)
    return dict(seed=seed,fitted=True,pick=pick,seconds=time.perf_counter()-start,truth_on_choice=pick['pattern'] in p,
                selected_excess=fit[pick['word']]>truth[pick['word']])


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('panel',choices=['development','disjoint']);q.add_argument('task',choices=['prepare','ceiling'])
    args=q.parse_args();out=OUT/f'collective_{args.panel}'
    sources=[Path(__file__),*(Path(__file__).with_name('innovation_'+p) for p in ['collective.py','collective_design.md','join.py','dual.py'])]
    hashes={p.name:hp(p) for p in sources}
    if args.task=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,finite=finite(),seeds=list(PANELS[args.panel])))
    else:
        assert json.loads((out/'freeze.json').read_bytes())['sources']==hashes
        upper=json.loads((OUT/f'join_{args.panel}'/'collective_ceiling.json').read_bytes())
        rows=[ceiling(x['seed'],args.panel) for x in upper['rows']]
        stages={'any_fitted':sum(r['fitted'] for r in rows)}
        yes=[x for x in rows if x.get('truth_on_choice')]
        stages.update(any_selected=len(yes),max_gate=sum(r['pick']['maximum']>=0 for r in yes),
                      sum_gate=sum(r['pick']['aggregate']>=0 for r in yes),
                      sum_only=sum(r['pick']['maximum']<0<=r['pick']['aggregate'] for r in yes))
        write(out/'ceiling.json',dict(stages=stages,rows=rows));print(stages)
