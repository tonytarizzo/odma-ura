"""Two charged fractional-moment diagnostics on the retained binary supercode."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from innovation_dual import CountBank, PolarCode, cavity_query, query
from innovation_join import joined_geometry,joined_scores
from innovation_moments import finite
from innovation_trial import OUT,PANELS,hp,measure,reconstruct,write


def rank(s, bank, fit, raw):
    seeds=sorted(fit);words,classes=joined_geometry();n=len(seeds)
    scale=s.noise_var+(s.k-fit.total())/s.model.n
    fields=np.empty((n,8,64))
    for i,w in enumerate(seeds):
        ix,phi=bank.atoms[w]
        fields[i]=(2*(raw[ix]+phi)*phi/scale).reshape(8,64)
    logp=math.log((1<<87)-1)-math.log((1<<203)-1)
    count=np.log([fit[w] for w in seeds]);bounds=[]
    for power in (1.,.5):
        tab=np.empty((n,64,4));tail=np.empty((n,64))
        for j,data in enumerate(classes):
            local=(-power*fields[:,:,j]@data.reshape(-1,8).T).reshape(n,4,-1)
            tab[:,j]=logsumexp(local,axis=2)
            tail[:,j]=logsumexp(local[:,0,data[0].any(axis=1)],axis=1)
        bounds.append(logp+power*count+joined_scores(tab,tail,words)[1])
    out={}
    for name,values in zip(('join','half','capped'),[*bounds,np.minimum(*bounds)]):
        i=np.argmax(values);out[name]=dict(word=seeds[i],score=float(values[i]))
    return out


def case(seed,panel):
    s,truth,meta,_,_=reconstruct(seed,panel)
    joined=json.loads((OUT/f'join_{panel}'/f'frame_{seed}.json').read_bytes())
    signed=json.loads((OUT/panel/f'frame_{seed}.json').read_bytes())
    fit=Counter(dict(meta['cancellation_action']));bank=CountBank(s,meta['bank'])
    raw=s.y-bank.matrix@bank.vector(fit)
    t=time.perf_counter();choices=rank(s,bank,fit,raw);cost=time.perf_counter()-t
    known,score=joined['scores']['join']
    np.testing.assert_allclose(choices['join']['score'],score,atol=1e-10)
    assert choices['join']['word']==known
    receipts={**signed['distinct'],**joined['calls']}
    action={str(tuple(v)):signed['arms'][k] for k,v in signed['chosen'].items()}
    action.update({str(tuple(v)):joined['arms'][k] for k,v in joined['chosen'].items()})
    code=PolarCode(87,512,16,4096)
    arms={k:joined['arms'][k] for k in ('join','rate')};arms['two_raw']=joined['base']
    for name in ('half','capped'):
        w=choices[name]['word'];p=s.model.split(w)[0];dest=(p,w);key=str(dest)
        llr,_=cavity_query(s,fit,raw,p,word=w)
        digest=hashlib.sha256(llr.tobytes()).hexdigest()
        if key not in action:
            start=time.perf_counter();out,ids,trace=query(s,bank.words,fit,raw,code,dest)
            m=measure(out,ids,truth);m.pop('action');action[key]=m
            receipts[key]=dict(llr=trace['llr'],seconds=time.perf_counter()-start)
        assert receipts[key]['llr']==digest
        choices[name].update(llr=digest,query_seconds=receipts[key]['seconds'])
        arms[name]=action[key]
    return dict(seed=seed,ranking_seconds=cost,choices=choices,arms=arms)


def summarize(rows):
    totals={a:{k:sum(r['arms'][a][k] for r in rows) for k in ('misses','false','floor')} for a in rows[0]['arms']}
    pairs={}
    for a in ('join','half','rate','two_raw'):
        d=[r['arms'][a]['misses']-r['arms']['capped']['misses'] for r in rows]
        f=totals['capped']['false']-totals[a]['false']
        pairs[a]=dict(saved=sum(d),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d),leave_best=sum(d)-max([0]+d),
                      worst=-min([0]+d),extra_false=f,passes=sum(x>0 for x in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
    return dict(frames=len(rows),totals=totals,pairs=pairs,ranking_seconds=sum(r['ranking_seconds'] for r in rows),
                changed_vs_join=sum(r['choices']['join']['word']!=r['choices']['capped']['word'] for r in rows),
                changed_vs_half=sum(r['choices']['half']['word']!=r['choices']['capped']['word'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['development','disjoint']);p.add_argument('task',choices=['prepare','run','summarize'])
    a=p.parse_args();path=OUT/f'capped_{a.panel}';src=Path(__file__)
    hashes={f.name:hp(f) for f in (src,src.with_name('innovation_capped_design.md'),src.with_name('innovation_join.py'),src.with_name('innovation_moments.py'))}
    if a.task=='prepare':
        if a.panel=='disjoint':assert all(x['passes'] for x in json.loads((OUT/'capped_development/summary.json').read_text())['pairs'].values())
        path.mkdir(parents=True,exist_ok=False);write(path/'freeze.json',dict(sources=hashes,finite=finite(),seeds=list(PANELS[a.panel])))
    elif a.task=='run':
        assert json.loads((path/'freeze.json').read_bytes())['sources']==hashes
        for seed in PANELS[a.panel]:
            f=path/f'frame_{seed}.json';write(f,case(seed,a.panel));print(seed,flush=True)
    else:print(json.dumps(summarize([json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))]),indent=2))
