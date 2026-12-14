"""Which finally unbanked true placements were actually issued in the last raw scan?"""
import argparse
from collections import Counter
import hashlib
import json
import time
import numpy as np

from innovation_error_attribution import GROUPS, RESULT, context
from frames import OUT,frame,read,write
from framework.polar_full_pattern import CountBank


def case(group,seed,targets):
    missing=[t for t in targets if t['category']=='no_banked_placement']
    row=dict(seed=seed,group=group,copies=sum(t['copies'] for t in missing),state={})
    if not missing:return row
    labels,source,_,obs=context(group,seed)
    fit=Counter(dict(source['cancellation_action']));open_slots=len(labels)-fit.total()
    if not open_slots:
        row['state']['no_scan_saturated']=row['copies'];return row
    s,truth,_=frame(seed,.25 if group.startswith('waterfall') else .5)
    assert labels==truth and hashlib.sha256(s.y.tobytes()).hexdigest()==obs
    bank=CountBank(s,source['bank'])
    residual=s.y-bank.matrix@bank.vector(fit)
    scores=np.abs(residual[s.model.positions]).sum(axis=1)
    queued=np.argsort(-scores,kind='stable')[:min(open_slots+1,4)]
    count=Counter()
    for t in missing:
        count['issued_without_banked_id' if t['pattern'] in queued else 'scan_did_not_issue']+=t['copies']
    row['state']=dict(count);return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--summarize',action='store_true')
    a=p.parse_args();output=OUT/'innovation'/'scan_attribution';output.mkdir(exist_ok=True)
    cases=[(g,s) for g,seeds in GROUPS.items() for s in seeds]
    if a.summarize:
        out={}
        for name,names in {'DEC39':['A','B','extra'],'DEC38':['waterfall_a','waterfall_b']}.items():
            rows=[read(output/f'frame_{s}.json') for g,s in cases if g in names]
            sums=sum((Counter(r['state']) for r in rows),Counter())
            assert sums.total()==sum(r['copies'] for r in rows)
            out[name]=dict(copies=sums.total(),state=dict(sums))
        print(json.dumps(out,indent=2))
    else:
        for group,seed in cases[a.worker::a.workers]:
            path=RESULT/f'frame_{seed}.json'
            while not path.exists():time.sleep(.25)
            row=case(group,seed,read(path)['targets']);write(output/f'frame_{seed}.json',row)
