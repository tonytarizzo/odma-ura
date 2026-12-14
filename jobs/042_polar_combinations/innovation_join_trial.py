"""Occupied-word challenge under nested global constituent joins, with matched paid destinations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from innovation_dual import CountBank,PolarCode,query
from innovation_join import finite,occupied
from innovation_trial import OUT,PANELS,hp,measure,reconstruct,write


def case(seed,panel):
    s,truth,meta,base,cost=reconstruct(seed,panel);m=s.model;fit=Counter(dict(meta['cancellation_action']))
    saved=json.loads((OUT/panel/f'frame_{seed}.json').read_bytes());arms=saved['arms'].copy()
    row=dict(seed=seed,base=saved['base'],arms=arms,chosen={},scores={},seconds=0.,calls={},reference=hp(OUT/panel/f'frame_{seed}.json'))
    if not fit:
        for mode in ['repeat','join','repeat_gate','join_gate','repeat_paid_join','rate_paid_join','block_paid_join',
                     'weak_paid_join','rate_paid_repeat','block_paid_repeat']:
            arms[mode]=saved['base']
        return row
    bank=CountBank(s,meta['bank']);raw=s.y-bank.matrix@bank.vector(fit);start=time.perf_counter()
    scores=occupied(s,bank,fit,raw);row['seconds']=time.perf_counter()-start;row['scores']=scores
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096);assert (code.information==m.code.information).all()
    outcomes={}
    for mode in ('rate','weak','occ_dual'):
        q=tuple(saved['chosen'][mode]);outcomes[q]=saved['arms'][mode]
    for mode,(w,G) in scores.items():
        q=(m.split(w)[0],w);row['chosen'][mode]=q
        if q not in outcomes:
            start=time.perf_counter();out,words,trace=query(s,bank.words,fit,raw,code,q)
            metric=measure(out,words,truth);metric.pop('action');outcomes[q]=metric
            row['calls'][str(q)]=dict(llr=trace['llr'],ids=trace['ids'],seconds=time.perf_counter()-start)
        arms[mode]=outcomes[q]
        gated=mode+'_gate';arms[gated]=arms[mode] if G>=0 else saved['base']
        if G>=0:row['chosen'][gated]=q
    for a,mode in [('rate','rate'),('block','occ_dual'),('weak','weak'),('repeat','repeat')]:
        arms[a+'_paid_join']=arms[mode] if scores['join'][1]>=0 else saved['base']
    for a,mode in [('rate','rate'),('block','occ_dual')]:
        arms[a+'_paid_repeat']=arms[mode] if scores['repeat'][1]>=0 else saved['base']
    return row


def summarize(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))];arms=rows[0]['arms'].keys()
    def metric(r,a):return r['base'] if a=='base' else r['arms'][a]
    totals={a:{k:sum(metric(r,a)[k] for r in rows) for k in ['misses','false','floor']} for a in ('base',*arms)}
    pairs={}
    for b,ctls in [('join_gate',['repeat_gate','dual_gate','rate_gate','base','repeat_paid_join','rate_paid_join','block_paid_join']),
                   ('repeat_gate',['dual_gate','rate_gate','base','block_paid_repeat','rate_paid_repeat']),
                   ('join',['repeat','occ_dual','rate','base']),('repeat',['occ_dual','rate','base'])]:
        for c in ctls:
            d=[metric(r,c)['misses']-metric(r,b)['misses'] for r in rows];f=totals[b]['false']-totals[c]['false']
            pairs[c+'/'+b]=dict(saved=sum(d),better=sum(v>0 for v in d),worse=sum(v<0 for v in d),
                leave_best=sum(d)-max([0]+d),worst=-min([0]+d),extra_false=f,
                passes=sum(v>0 for v in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
    return dict(frames=len(rows),totals=totals,pairs=pairs,seconds=sum(r['seconds'] for r in rows),
                issuances={a:sum(a in r['chosen'] for r in rows) for a in ['join','repeat','join_gate','repeat_gate']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);p.add_argument('mode',choices=['prepare','run','summarize'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);args=p.parse_args()
    out=OUT/f'join_{args.panel}';src=[Path(__file__),*(Path(__file__).with_name('innovation_'+a) for a in
                              ['join.py','join_design.md','sector.py','dual.py','trial.py'])]
    hashes={p.name:hp(p) for p in src}
    if args.mode=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(seeds=list(PANELS[args.panel]),sources=hashes,finite=finite()))
    elif args.mode=='run':
        assert hashes==json.loads((out/'freeze.json').read_bytes())['sources']
        for seed in list(PANELS[args.panel])[args.worker::args.workers]:
            path=out/f'frame_{seed}.json'
            if path.exists():raise FileExistsError(path)
            write(path,case(seed,args.panel));print(seed,flush=True)
    else:print(json.dumps(summarize(out),indent=2))
