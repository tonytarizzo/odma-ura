"""Matched root-only and per-node affine support projection at complete terminal frames."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_tree import query,finite
from hull_history import ROOT
from legal_repair import SEEDS,metrics
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry,make_frame

JOB=Path(__file__).resolve().parent


def endpoint(s,receipt,ids):
    fit=Counter(dict(receipt['fit']));truth=Counter(receipt['labels'])
    tic=time.perf_counter()
    bank=CountBank(s,receipt['bank']);new,_=bank.extend(ids)
    state,meta=bank.refit(fit) if new else (fit,None)
    assert not meta or meta['converged']
    out,_=support_completion(s,state,bank.words)
    watch=time.perf_counter()-tic
    return dict(action=sorted(out.items()),added_true=sorted(truth.keys()&set(new)),added_false=sorted(set(new)-truth.keys()),
                post_seconds=watch,**metrics(out,truth))


def observed_input(s,receipt):
    start=time.perf_counter()
    fit=Counter(dict(receipt['fit']));bank=CountBank(s,receipt['bank']);residual=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(residual[s.model.positions]).sum(axis=1)))
    llr,_=cavity_query(s,fit,residual,p);duration=time.perf_counter()-start
    assert hashlib.sha256(llr.tobytes()).hexdigest()==receipt['llr_sha256'] and p==receipt['pattern']
    return p,llr,duration


def frame(s,r,c,h):
    p,llr,setup=observed_input(s,r)
    pools={};arms={};search={};ordinary=c['read']['ordinary'];target=c['missing']
    for section in ['crc','hull']:
        support=set(c['read']['supports']['crc' if section=='crc' else 'full']['contains'])
        for method in ['root','tree']:
            name=method+'_'+section;tic=time.perf_counter();pool=query(s,p,llr,section,method);seconds=time.perf_counter()-tic
            pool['seconds']=seconds;pool['missing_returned']=sorted(set(pool['ids'])&set(target))
            assert set(pool['missing_returned'])<=support
            pools[name]=pool
            for mode,k in [('narrow','o128'),('wide','o4096')]:
                arm=mode+'_'+name;ids=list(dict.fromkeys(ordinary[k]+pool['selected']))
                arms[arm]=endpoint(s,r,ids)
                # Charge even a separate CRC128 call for the narrow hull union. This is a conservative upper bound.
                search[arm]=seconds+c['read']['charged'][k]
    for k in ['o128','o512','o4096','narrow_crc','wide_crc','narrow_full','wide_full']:
        arms[k]=c['endpoints'][k];search[k]=c['read']['charged'][k]
    arms['o1024']=h['arms']['o1024'];search['o1024']=h['search']['o1024']
    return dict(seed=r['seed'],eligible=True,pools=pools,arms=arms,search=search,terminal_setup=setup,targets=target,
                wide_ids=ordinary['o4096'],llr_sha256=c['llr_sha256'])


def aggregate(rows):
    e=[r for r in rows if r['eligible']];totals={};costs={};pairs={};gates={};coverage={}
    for k in e[0]['arms']:
        vals=[r['arms'][k] if r['eligible'] else r['base'] for r in rows]
        totals[k]={j:sum(v[j] for v in vals) for j in ('misses','false')}
        search=sum(r['search'][k] for r in e);post=sum(r['arms'][k]['post_seconds'] for r in e)
        costs[k]=dict(search=search,post=post,total=search+post+sum(r['terminal_setup'] for r in e))
    def compare(a,b):
        d=[r['arms'][b]['misses']-r['arms'][a]['misses'] if r['eligible'] else 0 for r in rows]
        saved=sum(d);wins=sum(z>0 for z in d);f=totals[a]['false']-totals[b]['false']
        return dict(saved=saved,wins=wins,ties=d.count(0),losses=sum(z<0 for z in d),leave_best=saved-max(d),extra_false=f,
                    passes=saved>=2 and wins>=2 and saved>max(d) and f<=saved)
    for sec in ['hull','crc']:
        for method in ['root','tree']:
            key=method+'_'+sec
            coverage[key]=dict(returned=sum(len(r['pools'][key]['missing_returned']) for r in e),
                beyond_wide=sum(len(set(r['pools'][key]['missing_returned'])-set(r['wide_ids'])) for r in e),
                selected_true=sum(len(set(r['pools'][key]['selected'])&set(r['targets'])) for r in e),
                table_bytes=list(map(float,np.quantile([r['pools'][key]['table_bytes'] for r in e],[0,.5,1]))),
                table_symbols=list(map(float,np.quantile([r['pools'][key]['table_symbols'] for r in e],[0,.5,1]))))
        for mode,base in [('narrow','o512'),('wide','o4096')]:
            k=mode+'_tree_'+sec;refs=[base,mode+'_root_'+sec,mode+'_full']
            pairs[k]={j:compare(k,j) for j in refs+['o1024']}
            cost=(costs[k]['total']<=costs['o4096']['total'] if mode=='narrow' else
                  costs[k]['total']-costs['o4096']['total']<=.5*costs['o4096']['search'])
            gates[k]=dict(cost=cost,passes=all(pairs[k][b]['passes'] for b in refs) and cost)
    return dict(frames=len(rows),eligible=len(e),totals=totals,costs=costs,pairs=pairs,gates=gates,coverage=coverage)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['inputs','chip','hard','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[]
    files=[JOB/k for k in ['hull_tree.py','hull_tree_trial.py','hull_tree_design.md','hull_search.py','hull_history.py']]
    h={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    paths=[f'frame_{s}.json' for s in SEEDS]
    digests={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for k in [a.inputs,a.chip,a.hard] for n in paths for p in [(k/n).resolve()]}
    (a.out/'freeze.json').write_text(json.dumps(dict(source=h,receipts=digests,finite=finite()),indent=2))
    for name in paths:
        r,c,old=(json.loads((k/name).read_bytes()) for k in [a.inputs,a.chip,a.hard])
        if r['eligible']:
            m,_=geometry(r['seed']);s,labels=make_frame(m,r['seed'],0)
            assert labels==r['labels'] and input_snapshot(s)==r['source']
            row=frame(s,r,c,old)
        else:row=dict(seed=r['seed'],eligible=False,base=c['base'])
        (a.out/name).write_text(json.dumps(row,allow_nan=False));rows.append(row)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in h.items())
    result=aggregate(rows);(a.out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print(json.dumps(dict(coverage=result['coverage'],gates=result['gates'])))

if __name__=='__main__':
    main()
