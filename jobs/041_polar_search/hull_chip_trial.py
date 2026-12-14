"""Measure the information and complete action supplied by physical-chip parity constraints."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_chip import ChipRows,finite,local
from hull_history import ROOT
from legal_repair import SEEDS,metrics
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry,make_frame

JOB=Path(__file__).resolve().parent


def stage(s,r,mats):
    fit=Counter(dict(r['fit']));truth=Counter(r['labels'])
    outbase=Counter(dict(r['base']))
    row=dict(seed=r['seed'],eligible=s.k-fit.total()==1,base=metrics(outbase,truth))
    if not row['eligible']:
        return row
    tic=time.perf_counter()
    B=CountBank(s,r['bank'])
    y=s.y-B.matrix@B.vector(fit)
    p=int(np.argmax(np.abs(y[s.model.positions]).sum(axis=1)))
    llr,_=cavity_query(s,fit,y,p)
    setup=time.perf_counter()-tic
    ids=sorted(w for w in truth.keys()-set(r['bank']) if w>>s.model.b==p)
    read,arms=local(s,p,llr,mats,ids)
    e={}
    for arm,words in arms.items():
        tic=time.perf_counter()
        bank=CountBank(s,r['bank'])
        new,_=bank.extend(words)
        action,detail=bank.refit(fit) if new else (fit,None)
        assert not detail or detail['converged']
        out,_=support_completion(s,action,bank.words)
        watch=time.perf_counter()-tic
        e[arm]=dict(action=sorted(out.items()),added_true=sorted(truth.keys()&set(new)),added_false=sorted(set(new)-truth.keys()),
                    post_seconds=watch,**metrics(out,truth))
    return dict(**row,pattern=p,llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),terminal_setup=setup,read=read,
                correct_fit=not(fit-truth),missing=ids,endpoints=e)


def aggregate(rows):
    elig=[r for r in rows if r['eligible']]
    arms=elig[0]['endpoints'];totals={};costs={}
    for name in arms:
        values=[r['endpoints'][name] if r['eligible'] else r['base'] for r in rows]
        totals[name]={k:sum(v[k] for v in values) for k in ('misses','false')}
        search=sum(r['read']['charged'][name] for r in elig)
        post=sum(r['endpoints'][name]['post_seconds'] for r in elig)
        setup=sum(r['terminal_setup'] for r in elig)
        fixed=rows[0]['generator_seconds'] if any(s in name for s in ('chips','coordinate','majority')) else 0.
        costs[name]=dict(search=search,post=post,terminal_setup=setup,generator=fixed,total=search+post+setup+fixed)
    def contrast(a,b):
        d=[r['endpoints'][b]['misses']-r['endpoints'][a]['misses'] if r['eligible'] else 0 for r in rows]
        gain=sum(d);wins=sum(x>0 for x in d);loss=totals[a]['false']-totals[b]['false']
        return dict(saved=gain,wins=wins,ties=d.count(0),losses=sum(x<0 for x in d),largest=max(d),leave_best=gain-max(d),
                    extra_false=loss,passes=gain>=2 and wins>=2 and gain>max(d) and loss<=gain)
    gates={};pairs={}
    for name,ctrl in [('chips','crc'),('majority','coordinate')]:
        # Shared ordinary128 guarantees the same incumbent whenever a guided proposal is absent.
        narrow='narrow_'+name;wide='wide_'+name
        tests={ref:contrast(narrow,ref) for ref in ['o512','narrow_full','narrow_'+ctrl]}
        baselines={ref:contrast(wide,ref) for ref in ['o4096','wide_full','wide_'+ctrl]}
        pairs[name]=dict(narrow=tests,wide=baselines)
        gates[name]=dict(narrow=all(z['passes'] for z in tests.values()) and costs[narrow]['total']<=costs['o4096']['total'],
            wide=all(z['passes'] for z in baselines.values()) and costs[wide]['total']-costs['o4096']['total']<=costs['o4096']['search']/2)
    coverage={}
    for method in ['full','crc','majority','coordinate','chips']:
        su=[r['read']['supports'][method] for r in elig]
        dim=[x['dim'] for x in su if x['dim'] is not None]
        cov=[set(r['read']['pools'][method]['ids'])&set(r['missing']) for r in elig]
        coverage[method]=dict(contained=sum(len(x['contains']) for x in su),returned=sum(map(len,cov)),
            missing_beyond_wide=sum(len(c-set(r['read']['ordinary']['o4096'])) for r,c in zip(elig,cov,strict=True)),empty=len(su)-len(dim),
            dim_summary=np.quantile(dim,[0,.5,1]).tolist() if dim else None,selected=sum(len(r['read']['pools'][method]['selected']) for r in elig))
    ranks=[len(r['read']['details']['selected_majority']) for r in elig]
    equal=sum(r['read']['supports']['chips']['dim']==r['read']['supports']['full']['dim'] for r in elig)
    return dict(frames=len(rows),eligible=len(elig),targets=sum(len(r['missing']) for r in elig),correct_fits=sum(r['correct_fit'] for r in elig),
                comparable_sections_equal=equal,selected_rank=np.quantile(ranks,[0,.5,1]).tolist(),coverage=coverage,
                totals=totals,costs=costs,gates=gates,contrast=pairs)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    sources=[JOB/n for n in ('hull_chip_design.md','hull_chip.py','hull_chip_trial.py','hull_search.py','hull_history.py')]
    paths=[args.inputs/f'frame_{s}.json' for s in SEEDS]
    assert all(p.is_file() for p in paths)
    fixed={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (args.out/'freeze.json').write_text(json.dumps(dict(source_sha256=fixed,inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        exact=finite()),indent=2))
    mats=None;rows=[];fixed_cost=0.
    for path in paths:
        r=json.loads(path.read_bytes())
        if r['eligible']:
            model,_=geometry(r['seed'])
            s,labels=make_frame(model,r['seed'],0)
            assert labels==r['labels'] and input_snapshot(s)==r['source']
            if mats is None:
                tic=time.perf_counter();mats=ChipRows(model.code);fixed_cost=time.perf_counter()-tic
            else:
                assert np.array_equal(mats.code.information,model.code.information)
            row=stage(s,r,mats)
            assert row['llr_sha256']==r['llr_sha256'] and row['pattern']==r['pattern']
            ref=json.loads((ROOT/'results/dec35_repair_study/legal/hull_scl'/path.name).read_bytes())
            assert row['read']['pools']['full']['ids']==ref['proposals']['hull']['ids']
            assert row['endpoints']['narrow_full']['action']==[tuple(q) for q in ref['arms']['hull']['action']]
        else:
            row=dict(seed=r['seed'],eligible=False,base=metrics(Counter(dict(r['base'])),Counter(r['labels'])))
        row.update(geometry_seconds=r['geometry_seconds'],prefix_seconds=r['prefix_seconds'],history_seconds=r['history']['history_seconds'])
        (args.out/path.name).write_text(json.dumps(row,allow_nan=False))
        rows.append(row)
    rows[0]['generator_seconds']=fixed_cost
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in fixed.items())
    out=aggregate(rows);out['generator_seconds']=fixed_cost
    (args.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(dict(gates=out['gates'],coverage=out['coverage'])))

if __name__=='__main__':
    main()
