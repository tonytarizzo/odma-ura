"""Reconstruct and test independent per-placement survivor orbits at a fixed positive-deficit endpoint."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from alternative_development import BASE,HISTORY,ROOT
from alternative_receiver import inner,wide,post
from alternative_sparse import lengths
from alternative_sparse_packed import representations,packed_winner
from baselines.polar import append_crc
from framework.polar_count_cavity import cavity_query
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import bits
from legal_repair import input_snapshot,metrics
from rollback_frames import geometry,make_frame


def placements(s,old):
    fit=Counter(dict(old['cancellation_action']));h=s.k-fit.total()
    if h<=0:return [],fit
    bank=CountBank(s,old['bank'])
    raw=s.y-bank.matrix @ bank.vector(fit)
    ranked=np.argsort(-np.abs(raw[s.model.positions]).sum(1),kind='stable')[:min(h+1,4)]
    chosen=[]
    for p in map(int,ranked):
        llr,ctx=cavity_query(s,fit,raw,p)
        chosen.append((p,llr,ctx['variance']))
    return chosen,fit


def screen(out):
    out.mkdir(parents=True,exist_ok=False);here=Path(__file__).parent
    (out/'freeze.json').write_text(json.dumps({f:hashlib.sha256((here/f).read_bytes()).hexdigest() for f in
                             ['alternative_multibank_design.md',Path(__file__).name,'alternative_sparse_packed.py','alternative_sparse.py']}))
    rows=[]
    for seed in range(7101,7229):
        name=f'frame_{seed}.json'; d=json.loads((BASE/'count_growth/main'/name).read_bytes());old=d['arms']['count_growth']
        truth=Counter(d['labels']); h=100-sum(v for _,v in old['cancellation_action'])
        hist=json.loads((HISTORY/'hull_scl'/name).read_bytes())
        incumbent=set(old['bank'])
        if h==1:incumbent.update(hist['arms']['wide']['ids'])
        missing=set(truth)-incumbent;calls=[];found=set(); control=set()
        if h:
            s,labels=make_frame(geometry(seed)[0],seed,0);assert labels==d['labels'] and input_snapshot(s)==d['input_snapshot']
            probes,fit=placements(s,old)
            for j,(p,llr,v) in enumerate(probes):
                digest=hashlib.sha256(llr.tobytes()).hexdigest()
                if h==1 and j==0:assert p==hist['pattern'] and digest==hist['query_sha256']
                paths,narrow=inner(s,p,llr);conventional=wide(s,p,llr,512);control.update(conventional)
                targets=sorted(w for w in missing if s.model.split(w)[0]==p)
                terms=lengths(paths,append_crc(np.array([bits(w%(1<<s.model.b),s.model.b) for w in targets]),16)) if targets else []
                _,counts=representations(paths,s.model.b,16,131072);affordable=sum(counts)<=131072
                covered=[w for w,t in zip(targets,terms,strict=True) if t in (3,5) and affordable]
                found.update(covered)
                prior=[q['query'] for q in old['meta']['queries'] if q['llr_sha256']==digest]
                calls.append(dict(p=p,rank=j+1,raw_input=digest,matched_prior=prior,targets=targets,terms=terms,covered=covered,
                                  counts=counts,raw_ids=narrow,ordinary512_ids=conventional))
        new_location=sorted({w for i,c in enumerate(calls) if h>1 or i for w in c['covered']})
        r=dict(seed=seed,h=h,calls=calls,covered=sorted(found),outside_matched=sorted(found-control),
               additional_locations=new_location)
        (out/name).write_text(json.dumps(r));rows.append(r)
    calls=[c for r in rows for c in r['calls']]
    a=sum(bool(r['additional_locations']) for r in rows);b=sum(bool(r['outside_matched']) for r in rows)
    result=dict(frames=len(rows),h=dict(Counter(r['h'] for r in rows)),calls=len(calls),cache_opportunities=sum(bool(c['matched_prior']) for c in calls),
                beyond_incumbent=sum(len(r['covered']) for r in rows),new_location_frames=a,new_location=sum(len(r['additional_locations']) for r in rows),
                beyond_matched_frames=b,beyond_matched=sum(len(r['outside_matched']) for r in rows),
                caps=sum(sum(c['counts'])>131072 for c in calls),passes=a>=2 and b>=1)
    print(result);(out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args();screen(a.out)
