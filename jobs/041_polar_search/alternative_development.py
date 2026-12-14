"""Reconstruct all 128 original development endpoints and score the preregistered search."""
from collections import Counter
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

from alternative_finite import finite
from alternative_receiver import context,inner,wide,candidate,post
from legal_repair import BASE,metrics,input_snapshot
from rollback_frames import geometry,make_frame

ROOT=Path(__file__).resolve().parents[2]
HISTORY=ROOT/'results/dec35_repair_study/legal'
ARMS=('ordinary256','ordinary512','wide','scl_hull','unrestricted','section','wide_unrestricted','wide_section')


def frame(seed):
    path=BASE/'count_growth/main'/f'frame_{seed}.json'
    olddata=json.loads(path.read_bytes()); old=olddata['arms']['count_growth']; truth=Counter(olddata['labels'])
    hist=json.loads((HISTORY/'hull_scl'/path.name).read_bytes())
    base=metrics(Counter(dict(old['action'])),truth)
    if sum(c for _,c in old['cancellation_action'])!=99:
        assert not hist['eligible'] and base==hist['base']
        return dict(seed=seed,eligible=False,arms={k:base for k in ARMS})
    s,labels=make_frame(geometry(seed)[0],seed,0)
    assert labels==olddata['labels'] and input_snapshot(s)==olddata['input_snapshot']
    p,llr,fit=context(s,old)
    assert p==hist['pattern'] and hashlib.sha256(llr.tobytes()).hexdigest()==hist['query_sha256']
    tick=time.perf_counter()
    paths,narrow=inner(s,p,llr)
    times={'raw128':time.perf_counter()-tick}
    assert narrow==hist['arms']['ordinary128']['ids']
    want=set(hist['missing'])
    ids={}; diag={}
    for key,width in (('ordinary256',256),('ordinary512',512),('wide',4096)):
        tick=time.perf_counter()
        ids[key]=wide(s,p,llr,width)
        times[key]=time.perf_counter()-tick
    assert ids['wide']==hist['arms']['wide']['ids']
    from legal_hull_scl import query
    tick=time.perf_counter(); ctrl=query(s,p,llr,paths,True); times['scl_hull']=times['raw128']+time.perf_counter()-tick
    assert ctrl['accepted']==hist['proposals']['hull']['accepted'] and ctrl['ids']==hist['proposals']['hull']['ids']
    ids['scl_hull']=narrow+ctrl['accepted']
    for mode in (('section','unrestricted') if seed%2 else ('unrestricted','section')):
        selected,payload,info=candidate(s,p,llr,paths if mode=='section' else None)
        times[mode]=times['raw128']+info['query_seconds']
        times['extra_'+mode]=info['query_seconds']+(times['raw128'] if mode=='section' else 0)
        ids[mode]=narrow+selected
        ids['wide_'+mode]=ids['wide']+selected
        pool={s.model.word(p,v) for v in payload}
        assert len(pool)==len(payload)
        info.update(true_in_ball=sorted(pool&want),beyond_wide=sorted((pool&want)-set(ids['wide'])),selected=selected)
        diag[mode]=info
    arms={}
    for key in ARMS:
        tick=time.perf_counter(); action,detail=post(s,old,fit,ids[key]); times['post_'+key]=time.perf_counter()-tick
        arms[key]=dict(**metrics(Counter(action),truth),action=sorted(action.items()),ids=ids[key],new_ids=detail['new_ids'])
    assert dict(arms['wide']['action'])==dict(hist['arms']['wide']['action'])
    assert dict(arms['scl_hull']['action'])==dict(hist['arms']['hull']['action'])
    return dict(seed=seed,eligible=True,arms=arms,diag=diag,missing=sorted(want),p=p,llr_digest=hist['query_sha256'],times=times)


def summary(rows):
    elig=[r for r in rows if r['eligible']]
    totals={a:dict(misses=sum(r['arms'][a]['misses'] for r in rows),false=sum(r['arms'][a]['false'] for r in rows)) for a in ARMS}
    times=dict(sum((Counter(r['times']) for r in elig),Counter()))
    diag={}; gates={}
    for mode in ('unrestricted','section'):
        info=[r['diag'][mode] for r in elig]
        diag[mode]=dict(pool=sum(i['returned'] for i in info),covered=sum(len(i['true_in_ball']) for i in info),
                        beyond_wide=sum(len(i['beyond_wide']) for i in info),above_threshold=sum(bool(i['selected']) for i in info),
                        caps=sum(i.get('cap_exceeded',False) for i in info))
        act='wide_'+mode
        d=[r['arms']['wide']['misses']-r['arms'][act]['misses'] for r in rows]
        additional_false=totals[act]['false']-totals['wide']['false']
        algcost=times['extra_'+mode]+max(0,times['post_'+act]-times['post_wide'])
        aug=sum(d)>=2 and sum(x>0 for x in d)>=2 and sum(d)>max(d) and additional_false<=sum(d) and algcost<=2*times['wide']
        inter=all(totals[mode][m]<=totals[k][m] for m in ('misses','false') for k in ('ordinary512','scl_hull'))
        inter &= times[mode]<=.8*min(times['ordinary512'],times['scl_hull'])
        gates[mode]=dict(gain=sum(d),win=sum(x>0 for x in d),loss=sum(x<0 for x in d),leave_best=sum(d)-max(d),
                         additional_false=additional_false,extra_cost=algcost,augment=bool(aug),intermediate=bool(inter))
    return dict(frames=len(rows),eligible=len(elig),totals=totals,times=times,diagnostics=diag,gates=gates)


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    job=Path(__file__).parent
    files=[job/k for k in ('alternative_design.md','alternative_join.py','alternative_receiver.py','alternative_finite.py','alternative_development.py')]
    (out/'freeze.json').write_text(json.dumps(dict(finite=finite(),source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})))
    rows=[]
    for seed in range(7101,7229):
        r=frame(seed); rows.append(r)
        (out/f'frame_{seed}.json').write_text(json.dumps(r,separators=(',',':'),allow_nan=False))
    report=summary(rows)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,required=True)
    main(ap.parse_args().out)
