"""Complete-count test of raw all-placement corrections for shared constituent consistency."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
from innovation_dual import CountBank,PolarCode,query
from innovation_join_raw import finite,select
from innovation_trial import OUT,PANELS,STUDY,hp,measure,reconstruct,write


def case(seed,panel):
    path=OUT/panel/f'frame_{seed}.json';old=json.loads(path.read_bytes());arms=old['arms'].copy()
    row=dict(seed=seed,base=old['base'],arms=arms,selection={},seconds=0.,reference=hp(path),furthest={})
    if not old['h']:
        arms['raw_repeat']=arms['raw_join']=row['base'];return row
    s,truth,meta,base,_=reconstruct(seed,panel);m=s.model;fit=Counter(dict(meta['cancellation_action']));bank=CountBank(s,meta['bank'])
    r=s.y-bank.matrix@bank.vector(fit);tick=time.perf_counter()
    options,scores=select(s,fit,r,meta['terminal_queries']);row['seconds']=time.perf_counter()-tick
    assert options[0]==old['chosen']['raw_dual'][0]
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    outcomes={old['chosen'][a][0]:arms[a] for a in ['magnitude','folded','raw_dual']}
    missing={w>>m.b for w in truth if w not in meta['bank']}
    for a,q in zip(['raw_repeat','raw_join'],options[1:]):
        if q not in outcomes:
            tic=time.perf_counter();out,words,info=query(s,bank.words,fit,r,code,(q,None))
            metric=measure(out,words,truth);metric.pop('action');outcomes[q]=metric
            row['furthest'][str(q)]=dict(ids=info['ids'],llr=info['llr'],seconds=time.perf_counter()-tic)
        arms[a]=outcomes[q];row['selection'][a]=dict(pattern=q,missing_placement=q in missing)
    return row


def aggregate(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))];vals={}
    def take(r,a):return r['base'] if a=='base' else r['arms'][a]
    for a in ('base','magnitude','folded','raw_dual','raw_repeat','raw_join'):
        vals[a]={k:sum(take(r,a)[k] for r in rows) for k in ['misses','false','floor']}
    pairs={}
    for b,ctls in [('raw_join',['raw_repeat','raw_dual','folded','magnitude','base']),('raw_repeat',['raw_dual','folded','magnitude','base'])]:
        for c in ctls:
            d=[take(r,c)['misses']-take(r,b)['misses'] for r in rows];fg=vals[b]['false']-vals[c]['false']
            pairs[c+'/'+b]=dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),
                                leave_best=sum(d)-max([0]+d),worst=-min([0]+d),extra_false=fg,
                                passes=sum(x>0 for x in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and fg<=sum(d))
    return dict(frames=len(rows),totals=vals,pairs=pairs,ranking_seconds=sum(r['seconds'] for r in rows),
                selected_missing={a:sum(r['selection'].get(a,{}).get('missing_placement',False) for r in rows) for a in ('raw_repeat','raw_join')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);p.add_argument('mode',choices=['prepare','run','summarize']);args=p.parse_args()
    out=OUT/f'join_raw_{args.panel}';src=[Path(__file__),*(Path(__file__).with_name('innovation_'+p) for p in
                                    ['join_raw.py','join_raw_design.md','sector.py','join.py','dual.py'])]
    hashes={p.name:hp(p) for p in src};seeds=list(PANELS[args.panel])
    if args.mode=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,seeds=seeds,finite=finite()))
    elif args.mode=='run':
        assert json.loads((out/'freeze.json').read_bytes())['sources']==hashes
        for seed in seeds:write(out/f'frame_{seed}.json',case(seed,args.panel));print(seed,flush=True)
    else:print(json.dumps(aggregate(out),indent=2))
