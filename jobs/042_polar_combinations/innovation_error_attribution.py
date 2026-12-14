"""Offline attribution of remaining count misses using frozen terminal actions on independent receiver panels."""
import argparse
from collections import Counter
from itertools import chain
import hashlib
import json
from pathlib import Path

from frames import OUT, PANELS, digest, frame, read, write
from framework.polar_constituent_challenge import finish as joined
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan

RESULT=OUT/'innovation'/'error_attribution'
GROUPS={**{g:PANELS[g] for g in ('A','B')},'extra':[*range(997001,997033),*range(997101,997133)],
        'waterfall_a':range(989201,989225),'waterfall_b':range(989301,989325)}
CATEGORIES=('bank_readout','fitted_wrong_only','fitted_true_companion','banked_placement_unfitted','no_banked_placement')


def context(group,seed):
    path=OUT/'joined_transfer'/group/f'{seed}.json';saved=read(path)
    if group in ('A','B'):
        old=read(OUT/'selected'/group/f'{seed}.json');cold=read(OUT/group/f'prefix_{seed}.json')
        assert old['y']==cold['y']
        labels=cold['labels']
    elif group=='extra':
        old=read(OUT/'transfer'/group/f'{seed}.json');labels=old['labels']
    else:
        old=read(OUT/'native'/group/f'combined_{seed}.json');labels=old['labels']
    assert old['y']==saved['y'] and old['seed']==saved['seed']==seed
    return labels,old['prefix'],saved['arms']['gated' if group.startswith('waterfall') else 'join'],saved['y']


def errors(group,seed):
    labels,prior,scored,obs=context(group,seed)
    truth=Counter(labels);action=Counter(dict(scored['action']));missing=truth-action
    excess=action-truth;occupancy=Counter(w>>87 for w in labels)
    assert missing.total()==scored['misses'] and excess.total()==scored['false']
    row=dict(seed=seed,group=group,y=obs,misses=missing.total(),false=excess.total(),readout=missing.total()-scored['bank_missing'],
             repeated_full_words=sum(truth.values())-len(truth),true_users_on_shared=sum(c for c in occupancy.values() if c>1),
             true_shared_placements=sum(c>1 for c in occupancy.values()),unfilled=100-action.total(),targets=[])
    if not missing:return row

    s,actual,_=frame(seed,.25 if group.startswith('waterfall') else .5)
    assert actual==labels and hashlib.sha256(s.y.tobytes()).hexdigest()==obs
    initial={k:prior[k] for k in ('complete','cancellation_action','bank')}
    out,meta=scan(s,dict(prior['output']),initial)
    out,meta=(rate if group.startswith('waterfall') else joined)(s,out,meta)
    bank=set(meta['bank']);fitted=Counter(dict(meta['cancellation_action']))
    assert Counter(out)==action and not (fitted-action) and set(action)<=bank
    assert sum(c for w,c in truth.items() if w not in bank)==scored['bank_missing']
    bank_p={w>>87 for w in bank};act_p={w>>87 for w in action};fit_p={w>>87 for w in fitted}
    for word,c in missing.items():
        p=word>>87
        fp=[w for w in fitted if w>>87==p]
        if word in bank:category='bank_readout'
        elif p in fit_p:category='fitted_true_companion' if any(w in truth for w in fp) else 'fitted_wrong_only'
        elif p in bank_p:category='banked_placement_unfitted'
        else:category='no_banked_placement'
        row['targets'].append(dict(word=word,pattern=p,copies=c,truth_pattern_count=occupancy[p],category=category,in_action=word in action,
                                   action_pattern=p in act_p,fit_pattern=p in fit_p,bank_pattern=p in bank_p,
                                   fitted_wrong=any(fitted[w]>truth[w] for w in fp),true_fitted=sum((fitted&truth)[w] for w in fp)))
    assert sum(t['copies'] for t in row['targets'] if t['category']=='bank_readout')==row['readout']
    return row


def summary(rows):
    out={k:sum(r[k] for r in rows) for k in ('misses','false','readout','repeated_full_words','true_users_on_shared','true_shared_placements','unfilled')}
    out['frames']=len(rows);out['frames_with_miss']=sum(r['misses']>0 for r in rows)
    cells={name:Counter() for name in CATEGORIES}
    for r in rows:
        for t in r['targets']:
            cells[t['category']]['shared' if t['truth_pattern_count']>1 else 'singleton']+=t['copies']
    out['copy_categories']={k:dict(v) for k,v in cells.items()}
    gates={'fitted':lambda t:t['fit_pattern'],'new_to_fit':lambda t:not t['fit_pattern'],
           'banked_unfitted':lambda t:t['bank_pattern'] and not t['fit_pattern'],'unbanked_placement':lambda t:not t['bank_pattern'],
           'any_banked_placement':lambda t:t['bank_pattern'],'any':lambda t:True}
    ceilings={}
    for name,accept in gates.items():
        counts=[]
        for r in rows:
            per_pattern=Counter()
            for t in r['targets']:
                if t['category']!='bank_readout' and accept(t):per_pattern[t['pattern']]+=t['copies']
            counts.append(per_pattern)
        ceilings[name]=dict(copies=sum(c.total() for c in counts),one_pattern=sum(max(c.values(),default=0) for c in counts),
                            frames=sum(bool(c) for c in counts))
    out['outside_bank_ceilings']=ceilings
    out['readout_positive_multiplicity']=sum(t['copies'] for r in rows for t in r['targets'] if t['in_action'])
    out['shared_pattern_misses']=sum(c['shared'] for c in cells.values())
    worst=sorted(rows,key=lambda r:(-r['misses'],r['seed']))
    out['top_frames']=[{k:r[k] for k in ('seed','misses','false','readout')} for r in worst[:5]]
    out['severe']={str(cut):dict(frames=sum(r['misses']>=cut for r in rows),misses=sum(r['misses'] for r in rows if r['misses']>=cut),
                                  absent=sum(t['copies'] for r in rows if r['misses']>=cut for t in r['targets'] if t['category']=='no_banked_placement'),
                                  shared=sum(t['copies'] for r in rows if r['misses']>=cut for t in r['targets'] if t['truth_pattern_count']>1))
                   for cut in (10,20)}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('prepare','run','summarize'));p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();all_cases=[(g,s) for g,seeds in GROUPS.items() for s in seeds]
    if a.task=='prepare':
        RESULT.mkdir(exist_ok=False)
        write(RESULT/'design.json',dict(source=digest(Path(__file__)),cases=all_cases,scope='post-hoc oracle error partition of completed physical receiver'))
    elif a.task=='run':
        assert read(RESULT/'design.json')['source']==digest(Path(__file__))
        for group,seed in all_cases[a.worker::a.workers]:
            write(RESULT/f'frame_{seed}.json',errors(group,seed));print(group,seed,flush=True)
    else:
        all_rows=[read(RESULT/f'frame_{s}.json') for g,s in all_cases]
        print(json.dumps({name:summary([r for r in all_rows if r['group'] in groups]) for name,groups in {
            **{g:[g] for g in GROUPS},'DEC39':['A','B','extra'],'DEC38':['waterfall_a','waterfall_b']}.items()},indent=2))
