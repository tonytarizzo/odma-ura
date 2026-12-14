"""Population ceiling using all outside-bank truth on actual failed wide queries."""
import argparse
import json
from pathlib import Path
import numpy as np
from innovation_tail_trial import context
from innovation_tail import actual
from innovation_tail_soft import finite,representation,row_keys
from innovation_trial import OUT,PANELS,hp,write


def opportunity(seed,panel,earlier):
    if not earlier['targets']:return dict(seed=seed,targets=[])
    s,truth,meta,fit,q,llr,v=context(seed,panel);t=actual();keys=row_keys(t)
    rows=[]
    for x in earlier['targets']:
        w=x['id'];p=s.model.split(w)[1]
        data=np.array([(p>>i)&1 for i in range(86,-1,-1)],np.uint8)
        z=t.collapse(data[None,:t.prefix],llr)[0]
        bits=data[t.prefix:]@t.gen[t.prefix:,-1,:]%2;err=(z<0)!=bits
        d={}
        for name,o in [('fixed',np.arange(t.length)),('adaptive',np.argsort(-abs(z),kind='stable'))]:
            idx=representation(keys,o,36,False);d[name]=int(err[idx].sum())
        rows.append(dict(**x,**d))
    return dict(seed=seed,targets=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','ceiling']);p.add_argument('panel',choices=['development','disjoint'])
    args=p.parse_args();out=OUT/f'tail_soft_{args.panel}';src=[Path(__file__),*(Path(__file__).with_name('innovation_'+s) for s in
                                  ['tail_soft.py','tail_soft_design.md','tail_trial.py','tail.py'])]
    hashes={p.name:hp(p) for p in src}
    if args.mode=='prepare':
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,seeds=list(PANELS[args.panel]),finite=finite()))
    else:
        assert json.loads((out/'freeze.json').read_bytes())['sources']==hashes
        earlier=json.loads((OUT/f'tail_{args.panel}'/'ceiling.json').read_bytes())
        rows=[opportunity(r['seed'],args.panel,r) for r in earlier['rows']];summary={}
        for name in ('fixed','adaptive'):
            for r in range(3):
                wins=[v['seed'] for v in rows if any(x['parent_retained'] and x[name]<=r for x in v['targets'])]
                summary[f'{name}{r}']=dict(frames=wins,passes=len(wins)>=2)
        write(out/'ceiling.json',dict(summary=summary,rows=rows));print(summary)
