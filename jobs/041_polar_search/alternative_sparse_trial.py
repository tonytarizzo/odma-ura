"""Stage 2 of the sparse-composite trial on its fixed development frames."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from alternative_development import BASE,HISTORY
from alternative_receiver import context,inner,post,wide
from alternative_sparse import materialize,finite
from alternative_sparse_receiver import best,composites
from legal_repair import metrics,input_snapshot
from legal_hull_scl import query
from rollback_frames import geometry,make_frame


def integrity():
    rng=np.random.default_rng(4212312)
    for n in range(4,22):
        rows=rng.choice(256,size=n,replace=False)
        paths=((rows[:,None]>>np.arange(7,-1,-1))&1).astype(np.uint8)
        from baselines.polar import append_crc
        for cap in (0,10,131072):
            fast,count=composites(paths,4,4,cap); orig,target=materialize(paths,4,4,cap)
            assert set(map(bytes,fast))==set(map(bytes,append_crc(orig,4))) and count==target
    return 54


def trial(out,screen):
    verified=integrity(); jobs=Path(__file__).parent
    assert json.loads((screen/'summary.json').read_bytes())['passes']
    out.mkdir(parents=True,exist_ok=False)
    (out/'freeze.json').write_text(json.dumps(dict(finite=verified,source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),jobs/'alternative_sparse_receiver.py',jobs/'alternative_sparse.py',jobs/'alternative_sparse_design.md']})))
    rows=[]; names=('ordinary512','scl_hull','wide','sparse','wide_sparse')
    for seed in range(7101,7229):
        fname=f'frame_{seed}.json'
        d=json.loads((BASE/'count_growth/main'/fname).read_bytes()); old=d['arms']['count_growth']
        expected=json.loads((screen/fname).read_bytes())
        h=json.loads((HISTORY/'hull_scl'/fname).read_bytes());truth=Counter(d['labels'])
        if expected['eligible']:
            s,labels=make_frame(geometry(seed)[0],seed,0)
            assert labels==d['labels'] and input_snapshot(s)==d['input_snapshot']
            p,llr,fit=context(s,old)
            assert hashlib.sha256(llr.tobytes()).hexdigest()==expected['source_sha256']
            t=time.perf_counter(); paths,narrow=inner(s,p,llr); times={'raw128':time.perf_counter()-t}; ids={}
            for which,w in (('wide',4096),('ordinary512',512)):
                t=time.perf_counter(); ids[which]=wide(s,p,llr,w);times[which]=time.perf_counter()-t
            t=time.perf_counter(); hp=query(s,p,llr,paths,True)
            times['scl_hull']=times['raw128']+time.perf_counter()-t
            ids['scl_hull']=narrow+hp['accepted']; assert ids['scl_hull']==h['arms']['hull']['ids']
            accepted,payload,diag=best(s,p,llr,paths); times['sparse']=times['raw128']+diag['query_seconds']
            assert diag['combinations']==expected['legal_combinations']
            found=set(s.model.word(p,v) for v in payload)
            assert (found&set(expected['targets']))==set(expected['covered']) and len(found)==len(payload)
            if seed in (7105,7228):
                orig,count=materialize(paths,s.model.b,s.model.code.crc_bits,131072)
                assert set(map(bytes,orig))==set(map(bytes,payload))
                if len(orig):
                    score=.5*np.einsum('ij,j->i',1.-2*s.model.code.encode(orig),llr)
                    maxscore=score.max()
                    amp=s.model.amplitudes[p]
                    check=[] if maxscore<=amp@amp/(2*s.noise_var)+s.model.B*np.log(2.) else [min(
                        s.model.word(p,orig[ix]) for ix in np.flatnonzero(score==maxscore))]
                    assert check==accepted
            ids['sparse']=narrow+accepted; ids['wide_sparse']=ids['wide']+accepted; arms={}
            for n in names:
                ts=time.perf_counter(); count,detail=post(s,old,fit,ids[n]);times['post_'+n]=time.perf_counter()-ts
                arms[n]=dict(**metrics(Counter(count),truth),output=sorted(count.items()),new=detail['new_ids'])
            assert dict(arms['wide']['output'])==dict(h['arms']['wide']['action'])
            row=dict(seed=seed,eligible=True,arms=arms,times=times,admitted=accepted,
                     new_true=sorted(set(arms['sparse']['new'])&set(truth)),diag=diag)
        else:
            row=dict(seed=seed,eligible=False,arms={n:metrics(Counter(dict(old['action'])),truth) for n in names})
        rows.append(row);(out/fname).write_text(json.dumps(row))
    totals={n:{k:sum(r['arms'][n][k] for r in rows) for k in ('misses','false')} for n in names}
    elig=[r for r in rows if r['eligible']];cost=dict(sum((Counter(r['times']) for r in elig),Counter()))
    d=[r['arms']['wide']['misses']-r['arms']['wide_sparse']['misses'] for r in rows]
    comp=all(totals['sparse'][k]<=totals[n][k] for n in ('ordinary512','scl_hull') for k in ('misses','false'))
    comp &= cost['sparse']<=.8*min(cost[n] for n in ('ordinary512','scl_hull'))
    aug=sum(d)>=2 and sum(x>0 for x in d)>=2 and sum(d)>max(d) and totals['wide_sparse']['false']-totals['wide']['false']<=sum(d)
    aug &= cost['sparse']+max(0,cost['post_wide_sparse']-cost['post_wide'])<=2*cost['wide']
    result=dict(frames=len(rows),eligible=len(elig),totals=totals,cost=cost,intermediate=bool(comp),augmentation=bool(aug),
         pool=sum(r['diag']['returned'] for r in elig),admitted=sum(len(r['admitted']) for r in elig),
         new_true=sum(len(r['new_true']) for r in elig),wide_gain=sum(d),wide_wins=sum(x>0 for x in d),wide_losses=sum(x<0 for x in d))
    print(result);(out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--screen',type=Path,required=True)
    a=p.parse_args();trial(a.out,a.screen)
