"""Forward capture in complete count-growth runs with archived chronology checks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from alternative_development import BASE,HISTORY
from alternative_receiver import context,inner
from alternative_sparse_cache import Capture,CapturingCode,prefix
from baselines.polar import PolarCode
from diagnose_count_growth import semantic
from legal_repair import input_snapshot
from rollback_frames import geometry,make_frame


def finite():
    rng=np.random.default_rng(412214)
    for n,b,c,width in [(16,4,4,8),(32,7,8,16),(512,87,16,128)]:
        for v in (np.zeros(n),rng.normal(size=n),rng.normal(size=n)):
            cache=Capture();cap=cache.factory(b,n,c,width);code=PolarCode(b,n,c,width)
            conventional=code.decode_list(v);ret=cap.decode_list(v)
            assert all(np.array_equal(x,y) for x,y in zip(conventional,ret,strict=True))
            raw,_=PolarCode(b+c,n,0,width).decode_list(v)
            stored=np.unpackbits(cache.saved[v.tobytes()][0],axis=1)[:,:b+c]
            assert np.array_equal(raw,stored) and not cap.capture.arm
            assert all(np.array_equal(x,y) for x,y in zip(conventional,cap.decode_list(v),strict=True))
    return 9


def run(out,start,stop):
    out.mkdir(parents=True,exist_ok=True)
    for seed in range(start,stop):
        dest=out/f'frame_{seed}.json'
        if dest.exists():continue
        s,labels=make_frame(geometry(seed)[0],seed,0)
        ref=json.loads((BASE/'count_growth/main'/dest.name).read_bytes())
        old=ref['arms']['count_growth']; action,history,cap=prefix(s)
        assert labels==ref['labels'] and input_snapshot(s)==ref['input_snapshot']
        assert semantic(history['rollback_action'])==ref['initial_action'] and history['base_bank']==ref['initial_bank']
        assert semantic(history['continuation'])==semantic(old['meta'])
        assert semantic(history['support_completion'])==semantic(old['completion'])
        assert semantic(history['action'])==old['action'] and semantic(history['cancellation_action'])==old['cancellation_action']
        assert history['bank']==old['bank'] and old['meta']['complete']
        r=dict(seed=seed,prefix_seconds=history['total_seconds'],queries=len(old['meta']['queries']),eligible=False)
        if sum(v for _,v in old['cancellation_action'])==99:
            p,llr,fit=context(s,old)
            hist=json.loads((HISTORY/'hull_scl'/dest.name).read_bytes())
            key=hashlib.sha256(llr.tobytes()).hexdigest()
            assert hist['query_sha256']==key and p==hist['pattern']
            tick=time.perf_counter(); paths,narrow=cap.query(s,p,llr); pre=time.perf_counter()-tick
            reference,ids=inner(s,p,llr)
            assert np.array_equal(reference,paths) and ids==narrow==hist['arms']['ordinary128']['ids']
            r.update(eligible=True,llr_sha256=key,p=p,raw_seconds=pre)
        r.update(cap.stats())
        dest.write_text(json.dumps(r))
        print(seed,round(r['prefix_seconds'],2),r['hits'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--start',type=int,default=7101);ap.add_argument('--stop',type=int,default=7229)
    args=ap.parse_args();print('finite',finite(),flush=True);run(args.out,args.start,args.stop)
