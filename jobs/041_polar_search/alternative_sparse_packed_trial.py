"""Compare packed and explicitly expanded sparse repair on every archived terminal input."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from baselines.polar import PolarCode
from alternative_development import BASE,HISTORY,ROOT
from alternative_sparse_packed import packed_winner,terminal
from alternative_sparse import materialize
from alternative_sparse_receiver import best
from alternative_receiver import context,inner,post,wide
from legal_hull_scl import query
from legal_repair import metrics,input_snapshot
from rollback_frames import geometry,make_frame

DIR=ROOT/'results/dec35_search_study/alternative'


def finite():
    rng=np.random.default_rng(734467);total=0
    for n,b,c,width in [(16,4,4,8),(32,7,8,16)]:
        code=PolarCode(b,n,c,width)
        for take in range(5,16):
            ids=rng.choice(1<<(b+c),take,replace=False)
            x=((ids[:,None]>>np.arange(b+c-1,-1,-1))&1).astype(np.uint8)
            a,cnt=materialize(x,b,c,131072)
            for L in (np.zeros(n),rng.normal(size=n)):
                y,v,diag=packed_winner(code,L,x)
                assert diag['combinations']==cnt
                if len(a):
                    raw=.5*np.einsum('ij,j->i',1.-2.*code.encode(a),L,optimize=False)
                    assert np.array_equal(y,a[np.argmax(raw)]) and v==raw.max()
                else:assert y is None
                total+=1
    return total


def trial(out):
    out.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).parent
    files=['alternative_sparse_cost_design.md','alternative_sparse_cache.py','alternative_sparse_packed.py',
           'alternative_sparse_cache_trial.py',Path(__file__).name,'alternative_sparse.py']
    (out/'freeze.json').write_text(json.dumps(dict(finite=finite(),source={f:hashlib.sha256((here/f).read_bytes()).hexdigest() for f in files})))
    for seed in range(7101,7229):
        name=f'frame_{seed}.json';src=json.loads((DIR/'sparse_trial'/name).read_bytes())
        if not src['eligible']:continue
        s,labels=make_frame(geometry(seed)[0],seed,0);truth=Counter(labels)
        d=json.loads((BASE/'count_growth/main'/name).read_bytes());old=d['arms']['count_growth']
        assert labels==d['labels'] and input_snapshot(s)==d['input_snapshot']
        p,llr,fit=context(s,old)
        hist=json.loads((HISTORY/'hull_scl'/name).read_bytes());assert p==hist['pattern'] and hist['query_sha256']==hashlib.sha256(llr.tobytes()).hexdigest()
        t=time.perf_counter();paths,narrow=inner(s,p,llr);cost={'cold128':time.perf_counter()-t}
        order=['packed','hull','ordinary512']
        for k in order[seed%3:]+order[:seed%3]:
            t=time.perf_counter()
            if k=='packed':picked,stats=terminal(s,p,llr,paths)
            elif k=='hull':
                hull=query(s,p,llr,paths,True)
                assert hull['ids']==hist['proposals']['hull']['ids'] and hull['accepted']==hist['proposals']['hull']['accepted']
            else:ordinary=wide(s,p,llr,512)
            cost[k]=time.perf_counter()-t
        assert picked==src['admitted'] and stats['combinations']==src['diag']['combinations']
        # Independent expanded-chip calculation on all eligible frames; outside timing.
        direct,payload,_=best(s,p,llr,paths);assert direct==picked and len(payload)==src['diag']['returned']
        count,detail=post(s,old,fit,narrow+picked);assert sorted(map(list,count.items()))==src['arms']['sparse']['output']
        r=dict(seed=seed,admitted=picked,combinations=stats['combinations'],time=cost,matched=True,**metrics(Counter(count),truth))
        (out/name).write_text(json.dumps(r))


def summarize(path,cache):
    rows=[json.loads(p.read_bytes()) for p in sorted(cache.glob('frame_*.json'))]
    assert len(rows)==128 and sum(r['eligible'] for r in rows)==49
    t=dict(sum((Counter(json.loads((path/f"frame_{r['seed']}.json").read_bytes())['time']) for r in rows if r['eligible']),Counter()))
    overhead=sum(r['capture_seconds'] for r in rows);raw=sum(r.get('raw_seconds',0) for r in rows)
    for k in ('packed','hull'):
        t[k+'_cached']=t[k]+raw+overhead
    result=dict(frames=len(rows),eligible=49,queries=sum(r['queries'] for r in rows),captures=sum(r['captures'] for r in rows),
                hits=sum(r['hits'] for r in rows),capture_seconds=overhead,query_raw_seconds=raw,stage=t,
                payload_data_bytes_max=max(r['bytes'] for r in rows),prefix_seconds=sum(r['prefix_seconds'] for r in rows),
                intermediate=t['packed_cached']<=.8*min(t['ordinary512'],t['hull_cached']))
    print(result);(path/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--cache',type=Path)
    a=ap.parse_args();summarize(a.out,a.cache) if a.cache else trial(a.out)
