"""Post-hoc complete-list ceilings for one final raw SCL4096 query on an unbanked placement."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from itertools import chain

import numpy as np

from frames import OUT,frame,read,write
from baselines.polar import PolarCode
from framework.polar_constituent_challenge import finish as joined
from framework.polar_count_cavity import cavity_query
from framework.polar_full_pattern import CountBank
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan
from innovation_error_attribution import GROUPS,RESULT,context

STORE=OUT/'innovation'/'oracle_requery'


def case(group,seed,occupied=False):
    audit=read(RESULT/f'frame_{seed}.json')
    targets=defaultdict(dict)
    for t in audit['targets']:
        eligible=t['fit_pattern'] and t['category']!='bank_readout' if occupied else t['category']=='no_banked_placement'
        if eligible:targets[t['pattern']][t['word']]=t['copies']
    row=dict(seed=seed,group=group,queries=[])
    if not targets:return row
    labels,src,prior_action,obs=context(group,seed);s,actual,_=frame(seed,.25 if group.startswith('waterfall') else .5)
    assert labels==actual and hashlib.sha256(s.y.tobytes()).hexdigest()==obs
    d={k:src[k] for k in ('complete','bank','cancellation_action')}
    out,meta=scan(s,dict(src['output']),d);calls={q['pattern']:q for q in meta['terminal_queries']}
    final,meta=(rate if group.startswith('waterfall') else joined)(s,out,meta)
    assert Counter(final)==Counter(dict(prior_action['action']))
    fit0=Counter(dict(d['cancellation_action']));fit1=Counter(dict(meta['cancellation_action']))
    old=CountBank(s,d['bank']);new=CountBank(s,meta['bank']);code=PolarCode(87,512,16,4096)
    r0=s.y-old.matrix@old.vector(fit0);r1=s.y-new.matrix@new.vector(fit1)
    for p,words in targets.items():
        if occupied:
            for donor in sorted(w for w in fit1 if w>>87==p):
                field,_=cavity_query(s,fit1,r1,p,word=donor)
                candidates,_=code.decode_list(field);ids=[s.model.word(p,x) for x in candidates]
                matched={w:c for w,c in words.items() if w in ids}
                row['queries'].append(dict(pattern=p,donor=donor,targets=sorted(words.items()),match=sorted(matched.items()),
                                           found=sum(matched.values()),ids=ids,llr_hash=hashlib.sha256(field.tobytes()).hexdigest()))
            continue
        llr1,_=cavity_query(s,fit1,r1,p);duplicate=False
        if p in calls:
            assert not calls[p]['ids']
            llr0,_=cavity_query(s,fit0,r0,p)
            duplicate=np.array_equal(llr0.view(np.uint8),llr1.view(np.uint8))
        if duplicate:ids=[]
        else:
            candidates,_=code.decode_list(llr1);ids=[s.model.word(p,x) for x in candidates]
        match=sum(c for w,c in words.items() if w in ids)
        row['queries'].append(dict(pattern=p,target_count=sum(words.values()),found=match,ids=ids,already_issued=p in calls,
                                   duplicate=duplicate,llr_hash=hashlib.sha256(llr1.tobytes()).hexdigest()))
    return row


def summary(rows):
    out={}
    for name,select in [('already_issued',lambda q:q['already_issued']),('duplicate',lambda q:q['duplicate']),
                        ('issued_changed',lambda q:q['already_issued'] and not q['duplicate']),
                        ('new_to_scan',lambda q:not q['already_issued']),('any_unbanked',lambda q:True)]:
        qr=[[q for q in r['queries'] if select(q)] for r in rows]
        out[name]=dict(target_copies=sum(q['target_count'] for qs in qr for q in qs),query_pairs=sum(len(qs) for qs in qr),
                       found=sum(q['found'] for qs in qr for q in qs),positive_frames=sum(any(q['found'] for q in qs) for qs in qr),
                       one_query=sum(max((q['found'] for q in qs),default=0) for qs in qr))
    return out


def occupied_summary(rows):
    total=union=queries=one=frames=0
    for row in rows:
        target={};found={}
        for q in row['queries']:target.update(q['targets']);found.update(q['match'])
        total+=sum(target.values());union+=sum(found.values());queries+=len(row['queries'])
        one+=max((q['found'] for q in row['queries']),default=0);frames+=bool(found)
    return dict(target_copies=total,found_once_per_id=union,query_pairs=queries,one_query=one,positive_frames=frames)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--summarize',action='store_true')
    p.add_argument('--occupied',action='store_true');a=p.parse_args()
    root=STORE.with_name('oracle_occupied_requery') if a.occupied else STORE
    root.mkdir(exist_ok=True);cases=[(g,s) for g,seeds in GROUPS.items() for s in seeds]
    if a.summarize:
        summarize=occupied_summary if a.occupied else summary
        print(json.dumps({name:summarize([read(root/f'frame_{s}.json') for g,s in cases if g in groups]) for name,groups in
              {'DEC39':['A','B','extra'],'DEC38':['waterfall_a','waterfall_b']}.items()},indent=2))
    else:
        for group,seed in cases[a.worker::a.workers]:write(root/f'frame_{seed}.json',case(group,seed,a.occupied));print(seed,flush=True)
