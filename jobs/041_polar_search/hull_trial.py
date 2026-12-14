"""Paired causal-hull repair opportunity, complete terminal readouts and prescribed comparison gates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_history import ROOT,DIFFERENCE
from hull_search import decode_local,finite
from legal_repair import SEEDS,metrics
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from rollback_frames import geometry,make_frame
from diagnose_native_rate_zero import input_snapshot

JOB=Path(__file__).resolve().parent


def score_receipt(r,folder):
    truth=Counter(r['labels'])
    base=metrics(Counter(dict(r['base'])),truth)
    row=dict(seed=r['seed'],eligible=r['eligible'],base=base,changed=False,history=r['history'],geometry_seconds=r['geometry_seconds'],
             prefix_seconds=r['prefix_seconds'],source_seconds=r['source_seconds'])
    if not r['eligible']:
        return row
    p=r['pattern'];fit=Counter(dict(r['fit']))
    m,_=geometry(r['seed']);s,labels=make_frame(m,r['seed'],0)
    assert labels==r['labels'] and input_snapshot(s)==r['source']
    B=CountBank(s,r['bank']);res=s.y-B.matrix@B.vector(fit)
    assert p==int(np.argmax(np.abs(res[m.positions]).sum(axis=1)))
    llr,_=cavity_query(s,fit,res,p)
    with np.load(folder/f"input_{r['seed']}.npz") as arrays:
        assert np.array_equal(arrays['now'],llr) and np.array_equal(m.amplitudes[p],arrays['amplitudes'])
        prev=arrays['old']
    old=prev if prev.size else None
    if old is not None:
        assert hashlib.sha256(old.tobytes()).hexdigest()==r['prior_llr_sha256']
        assert np.max(np.abs(old*r['prior_variance']-llr*s.noise_var))>DIFFERENCE
    missing=sorted(w for w in truth.keys()-set(r['bank']) if w>>m.b==p)
    read,arms=decode_local(s,p,llr,old,r['prior_variance'],missing)
    endpoints={}
    for key,ids in arms.items():
        tic=time.perf_counter()
        bank=CountBank(s,r['bank'])
        new,_=bank.extend(ids)
        action,detail=bank.refit(fit) if new else (fit,None)
        assert not detail or detail['converged']
        output,_=support_completion(s,action,bank.words)
        elapsed=time.perf_counter()-tic
        endpoints[key]=dict(action=sorted(output.items()),added_true=sorted(truth.keys()&set(new)),added_false=sorted(set(new)-truth.keys()),
                            post_seconds=elapsed,**metrics(output,truth))
    for name,pool in read['pools'].items():
        contained=read['supports'].get(name)
        if contained:
            assert set(pool['ids']).intersection(missing)<=set(contained['contains'])
    row.update(changed=old is not None,stage=r['prior_stage'],pattern=p,old_variance=r['prior_variance'],variance=s.noise_var,
               missing=missing,read=read,endpoints=endpoints,setup_seconds=r['terminal_setup_seconds'],
               history_access_seconds=r['history_access_seconds'],llr_sha256=r['llr_sha256'],old_llr_sha256=r['prior_llr_sha256'])
    if r['seed'] in SEEDS:
        ref=json.loads((ROOT/'results/dec35_repair_study/legal/hull_scl'/f"frame_{r['seed']}.json").read_bytes())
        assert r['llr_sha256']==ref['query_sha256'] and read['pools']['now']['ids']==ref['proposals']['hull']['ids']
        assert Counter(dict(endpoints['now']['action']))==Counter(dict(ref['arms']['hull']['action']))
        assert Counter(dict(endpoints['o4096']['action']))==Counter(dict(ref['arms']['wide']['action']))
    return row


def summarize(rows):
    eligible=[r for r in rows if r['eligible']]
    actual=[r for r in eligible if r['changed']]
    names=eligible[0]['endpoints']
    totals={};costs={}
    common=sum(r['geometry_seconds']+r['prefix_seconds'] for r in rows)
    recording=sum(r['history']['history_seconds'] for r in rows)
    costly={'old','two_single','join_scale','join_physical','meet_scale','meet_physical'}
    for name in names:
        values=[r['endpoints'][name] if r['eligible'] else r['base'] for r in rows]
        totals[name]={key:sum(v[key] for v in values) for key in ('misses','false')}
        hist=name.removeprefix('wide_') in costly
        lookup=sum(r['history_access_seconds'] for r in eligible) if hist else 0.
        terminal_setup=sum(r['setup_seconds'] for r in eligible)
        search=sum(r['read']['charged'][name] for r in eligible)
        readout=sum(r['endpoints'][name]['post_seconds'] for r in eligible)
        overhead=(recording if hist else 0)+lookup
        costs[name]=dict(search=search,readout=readout,history=overhead,terminal_setup=terminal_setup,
                         incremental=search+readout+overhead+terminal_setup,whole=common-recording+search+readout+overhead+terminal_setup)
    def contrast(a,b):
        gains=[r['endpoints'][b]['misses']-r['endpoints'][a]['misses'] if r['eligible'] else 0 for r in rows]
        net=sum(gains);wins=sum(g>0 for g in gains)
        loss=totals[a]['false']-totals[b]['false']
        return dict(saved=net,wins=wins,ties=gains.count(0),losses=sum(g<0 for g in gains),after_best=net-max([0]+gains),
                    extra_false=loss,passes=net>=2 and wins>=2 and net>max(gains) and loss<=net)
    comparisons={};gates={}
    for kind in ('join','meet'):
        key=kind+'_physical';control=kind+'_scale'
        comps={name:contrast(key,name) for name in ['now','o512','current256',control]}
        wide={name:contrast('wide_'+key,name) for name in ['o4096','wide_now']}
        extra=sum(len(set(r['endpoints']['wide_'+key]['added_true'])-set(r['endpoints']['wide_'+control]['added_true'])) for r in actual)
        comparisons[kind]=dict(standalone=comps,wide=wide)
        gates[kind]=dict(standalone=all(c['passes'] for c in comps.values()) and costs[key]['incremental']<=costs['o4096']['incremental'],
            wide=all(c['passes'] for c in wide.values()) and extra>0 and
                 costs['wide_'+key]['incremental']-costs['o4096']['incremental']<=costs['o4096']['search']/2,
            wide_exclusive_over_scale=extra)
    opportunity={}
    for name in ['now','current256','old','join_physical','meet_physical','join_scale','meet_scale','two_single']:
        contained=[];returned=[];selected=[];exclusive=[];dims=[];misses=0
        for r in actual:
            pool=r['read']['pools'][name]
            m=set(r['missing']);w=set(r['read']['ordinary']['o4096'])
            if name!='two_single':
                su=r['read']['supports'][name]
                contained.extend(su['contains'])
                if su['dim'] is None: misses+=1
                else: dims.append(su['dim'])
            returned.extend(m&set(pool['ids']))
            selected.extend(m&set(pool['selected']))
            exclusive.extend(m&set(pool['ids'])-w)
        opportunity[name]=dict(contained=len(contained) if name!='two_single' else None,returned=len(returned),selected=len(selected),
                               returned_beyond_wide=len(exclusive),empty=misses if name!='two_single' else None,
                               dim_quartiles=np.quantile(dims,[0,.25,.5,.75,1]).tolist() if dims else None)
    return dict(frames=len(rows),eligible=len(eligible),distinct_inputs=len(actual),targets=sum(len(r['missing']) for r in actual),
                stages=dict(Counter(r['stage'] for r in actual)),totals=totals,costs=costs,gates=gates,comparison=comparisons,
                opportunity=opportunity,geometry_and_observed_prefix=common,history_seconds=recording,
                history_peak_llr_bytes=max(r['history']['stored_llr_bytes'] for r in rows))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    sources=[JOB/n for n in ('hull_design.md','hull_history.py','hull_inputs.py','hull_search.py','hull_trial.py')]
    sources.extend(ROOT/'jobs/040_polar_repair'/n for n in ('legal_hull_scl.py','legal_repair.py'))
    paths=[args.inputs/f'frame_{s}.json' for s in SEEDS]
    if not all(p.is_file() for p in paths):
        raise ValueError('Incomplete input panel')
    fixed={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (args.out/'freeze.json').write_text(json.dumps(dict(source_sha256=fixed,inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                                             exact_cases=finite()),indent=2))
    rows=[]
    for p in paths:
        row=score_receipt(json.loads(p.read_bytes()),args.inputs)
        (args.out/p.name).write_text(json.dumps(row,allow_nan=False))
        rows.append(row)
        if row['eligible']:print(row['seed'],'verified',flush=True)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in fixed.items())
    result=summarize(rows)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(dict(gates=result['gates'],coverage=result['opportunity'])))

if __name__=='__main__':
    main()
