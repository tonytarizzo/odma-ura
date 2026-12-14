"""Complete-count trial of future-constituent-guided SCL on paid terminal CRC failures."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from innovation_dual import CountBank, PolarCode, added, cavity_query, support_completion
from innovation_sector import geometry as projection_geometry, selected, trie_decode
from innovation_sector_finite import finite
from innovation_trial import OUT,PANELS,STUDY,hp,measure,reconstruct,write
from provisional_trial import BASE

ARMS=('trellis','sc','shortened','wide8192')


def paid_input(s,prior,queries):
    which=max(i for i,q in enumerate(queries) if not q['ids'])
    bank=CountBank(s,prior['bank']);fit=Counter(dict(prior['cancellation_action']))
    for i,q in enumerate(queries[:which+1]):
        r=s.y-bank.matrix@bank.vector(fit)
        llr,_=cavity_query(s,fit,r,q['pattern'])
        assert hashlib.sha256(llr.tobytes()).hexdigest()==q['llr_sha256']
        if i==which:return q['pattern'],llr
        fit=added(bank,fit,q['ids'])


def case(seed,panel):
    s,truth,meta,base,costs=reconstruct(seed,panel);m=s.model;bank=CountBank(s,meta['bank'])
    fitted=Counter(dict(meta['cancellation_action']));obs=meta['terminal_queries'];h=s.k-fitted.total()
    saved=json.loads((OUT/panel/f'frame_{seed}.json').read_bytes())
    inc=measure(base,bank.words,truth);inc.pop('action')
    assert saved['base']==inc
    row=dict(seed=seed,h=h,base=inc,magnitude=saved['arms']['magnitude'],costs=costs,arms={a:inc for a in ARMS})
    if not h or not any(not q['ids'] for q in obs):return row
    if panel=='development':
        prior=json.loads((BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())['arms']['count_growth']
    elif panel=='disjoint':
        prior=json.loads((BASE/'paper_position/terminal_local/main'/f'frame_{seed}.json').read_bytes())['baseline']
    else:raise ValueError('Fresh sector run requires a retained cold prefix')
    p,llr=paid_input(s,prior,obs)
    tick=time.perf_counter();geom=projection_geometry();setup=time.perf_counter()-tick
    tick=time.perf_counter();tr,sc,short=geom.score(llr);ranking_seconds=time.perf_counter()-tick
    top=selected(tr,4096);trie={'trellis':top,'sc':selected(sc,4096,len(top)),'shortened':selected(short,4096,len(top))}
    outside=[w for w in truth if m.split(w)[0]==p and w not in set(bank.words)]
    row['sector']=dict(pattern=p,llr=hashlib.sha256(llr.tobytes()).hexdigest(),size=len(top),setup_seconds=setup,seconds=ranking_seconds,
        truth_outside=outside,truth_sectors={a:[(m.split(w)[1]>>(m.b-12)) in set(ls.tolist()) for w in outside] for a,ls in trie.items()},
        mass=float(np.exp(tr[top]-np.logaddexp.reduce(tr)).sum()))
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,8192);assert (code.information==m.code.information).all()
    cache={}
    for a in ARMS:
        tick=time.perf_counter()
        if a=='wide8192':ids,_=code.decode_list(llr)
        else:
            key=tuple(sorted(trie[a].tolist()))
            if key not in cache:cache[key]=trie_decode(code,llr,np.array(key),12,4096)[0]
            ids=cache[key]
        qtime=time.perf_counter()-tick
        words=[m.word(p,x) for x in ids];ctx=CountBank(s,bank.words);fit=added(ctx,fitted,words)
        action,_=support_completion(s,fit,ctx.words)
        metric=measure(action,ctx.words,truth);metric.pop('action')
        row['arms'][a]=dict(**metric,ids=words,query_seconds=qtime)
    return row


def summary(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))]
    def val(r,a):return r[a] if a in ('base','magnitude') else r['arms'][a]
    totals={a:{k:sum(val(r,a)[k] for r in rows) for k in ('misses','false','floor')} for a in ('base','magnitude',*ARMS)}
    pairs={}
    for a in ('base','magnitude','sc','shortened','wide8192'):
        d=[val(r,a)['misses']-val(r,'trellis')['misses'] for r in rows]
        f=totals['trellis']['false']-totals[a]['false']
        pairs[a]=dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),leave_best=sum(d)-max([0]+d),
                      worst=-min([0]+d),false_extra=f,passes=sum(x>0 for x in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
    active=[r for r in rows if 'sector' in r]
    return dict(frames=len(rows),eligible=len(active),totals=totals,pairs=pairs,
        missing_on_query=sum(len(r['sector']['truth_outside']) for r in active),
        outside_retained={a:sum(sum(r['sector']['truth_sectors'][a]) for r in active) for a in ARMS[:-1]},
        median_sector_count=float(np.median([r['sector']['size'] for r in active])) if active else None,
        lookahead_seconds=sum(r['sector']['seconds'] for r in active),
        new_beyond_wide=sum(bool(set(r['sector']['truth_outside'])&set(r['arms']['trellis']['ids'])-set(r['arms']['wide8192']['ids'])) for r in active))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);p.add_argument('mode',choices=['prepare','run','summarize'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);args=p.parse_args()
    out=OUT/f'sector_{args.panel}';src=[Path(__file__),*(Path(__file__).with_name(f'innovation_{a}') for a in
                                          ['sector.py','sector_design.md','sector_finite.py','trial.py','dual.py'])]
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
