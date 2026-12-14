"""Measure exact hard-channel information on the two previously frozen chip supports."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_hard import query,finite
from hull_chip import ChipRows,independent_rows
from hull_history import ROOT
from hull_search import raw
from legal_repair import SEEDS,metrics,syndrome
from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry,make_frame

JOB=Path(__file__).resolve().parent


def frame(r,ctl,s,mats):
    fit=Counter(dict(r['fit']));truth=Counter(r['labels']);model=s.model
    tic=time.perf_counter()
    bank=CountBank(s,r['bank']);residual=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(residual[model.positions]).sum(axis=1)));llr,_=cavity_query(s,fit,residual,p)
    terminal_setup=time.perf_counter()-tic
    assert hashlib.sha256(llr.tobytes()).hexdigest()==r['llr_sha256']==ctl['llr_sha256']
    ordinary=ctl['read']['ordinary'];arms={};prop={};search={}
    tic=time.perf_counter()
    ordinary1024=PolarCode(model.b,model.code.n,model.code.crc_bits,1024)
    arms['o1024']=[model.word(p,x) for x in ordinary1024.decode_list(llr)[0]]
    search['o1024']=time.perf_counter()-tic
    for mode in ('chips','majority'):
        tic=time.perf_counter()
        if mode=='chips':
            leaves=raw(model,llr,128)
            coded=mats.inner.encode(leaves)
            pos=np.flatnonzero(np.all(coded==coded[0],axis=0));values=coded[0,pos]
            narrow=[model.word(p,v[:model.b]) for v in leaves[syndrome(leaves,model.b,model.code.crc_bits)==0]]
            assert narrow==ordinary['o128']
        else:
            pos,_=independent_rows(mats.keys,np.argsort(-np.abs(llr),kind='stable'),np.logaddexp(0.,-np.abs(llr)))
            values=(llr[pos]<0).astype(np.uint8)
        selection=time.perf_counter()-tic
        detail=ctl['read']['details']
        assert pos.tolist()==detail['unanimous_positions' if mode=='chips' else 'selected_majority']
        assert values.tolist()==detail['unanimous_values' if mode=='chips' else 'hard']
        tic=time.perf_counter();res=query(s,p,llr,mats,pos,values);guided=time.perf_counter()-tic
        assert (set(res['ids'])&set(ctl['missing']))<=set(ctl['read']['supports'][mode]['contains'])
        prop[mode]=dict(**res,selection_seconds=selection)
        arms[mode]=res['selected'];search[mode]=selection+guided
        for sel,old in [('narrow','o128'),('wide','o4096')]:
            k=sel+'_'+mode
            arms[k]=list(dict.fromkeys(ordinary[old]+arms[mode]))
            search[k]=search[mode]+(0. if mode=='chips' and sel=='narrow' else ctl['read']['charged'][old])
    endpoints={}
    for k,ids in arms.items():
        tic=time.perf_counter()
        bank=CountBank(s,r['bank']);new,_=bank.extend(ids)
        state,meta=bank.refit(fit) if new else (fit,None)
        assert not meta or meta['converged']
        out,_=support_completion(s,state,bank.words)
        t=time.perf_counter()-tic
        endpoints[k]=dict(action=sorted(out.items()),added_true=sorted(truth.keys()&set(new)),added_false=sorted(set(new)-truth.keys()),
                          post_seconds=t,**metrics(out,truth))
    return dict(seed=r['seed'],eligible=True,proposals=prop,arms=endpoints,search=search,terminal_setup=terminal_setup)


def aggregate(rows,control,setup):
    elig=[r for r in rows if r['eligible']];ctls=[c for c in control if c['eligible']]
    totals={};costs={};data={}
    for k in elig[0]['arms']:
        data[k]=[r['arms'][k] if r['eligible'] else r['base'] for r in rows]
        q=sum(r['search'][k] for r in elig);post=sum(r['arms'][k]['post_seconds'] for r in elig)
        costs[k]=dict(search=q,post=post,total=q+post+sum(r['terminal_setup'] for r in elig)+(setup if k!='o1024' else 0.))
    for k in ['o128','o512','o4096','narrow_crc','narrow_chips','narrow_majority','narrow_full','wide_chips','wide_majority','wide_full']:
        n='causal_'+k if k.startswith(('narrow','wide')) else k
        data[n]=[r['endpoints'][k] if r['eligible'] else r['base'] for r in control]
        q=sum(r['read']['charged'][k] for r in ctls);post=sum(r['endpoints'][k]['post_seconds'] for r in ctls)
        costs[n]=dict(search=q,post=post,total=q+post+sum(r['terminal_setup'] for r in ctls)+(setup if k.endswith(('chips','majority')) else 0.))
    for k,rs in data.items():
        totals[k]={met:sum(r[met] for r in rs) for met in ('misses','false')}
    def comp(a,b):
        diff=[y['misses']-x['misses'] for x,y in zip(data[a],data[b],strict=True)]
        g=sum(diff);win=sum(d>0 for d in diff);false=totals[a]['false']-totals[b]['false']
        return dict(gain=g,wins=win,losses=sum(d<0 for d in diff),ties=diff.count(0),leave_best=g-max(diff),extra_false=false,
                    passes=g>=2 and win>=2 and g>max(diff) and false<=g)
    pairs={};gates={};coverage={}
    for mode in ('chips','majority'):
        coverage[mode]=dict(contains=sum(len(c['read']['supports'][mode]['contains']) for c in ctls),
            returned=sum(len(set(r['proposals'][mode]['ids'])&set(c['missing'])) for r,c in zip(elig,ctls,strict=True)),
            selected=sum(len(set(r['proposals'][mode]['selected'])&set(c['missing'])) for r,c in zip(elig,ctls,strict=True)),
            beyond_wide=sum(len((set(r['proposals'][mode]['ids'])&set(c['missing']))-set(c['read']['ordinary']['o4096'])) for r,c in zip(elig,ctls,strict=True)))
        for sel,old in [('narrow','o512'),('wide','o4096')]:
            k=sel+'_'+mode;refs=[old,'causal_'+k,'causal_'+sel+'_full']
            pairs[k]={b:comp(k,b) for b in refs+['o1024']}
            cost=(costs[k]['total']<=costs['o4096']['total'] if sel=='narrow' else
                  costs[k]['total']-costs['o4096']['total']<=.5*costs['o4096']['search'])
            gates[k]=dict(pass_gate=all(pairs[k][b]['passes'] for b in refs) and cost,cost=cost)
    return dict(frames=len(rows),eligible=len(elig),totals=totals,costs=costs,comparisons=pairs,gates=gates,coverage=coverage)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','control','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    paths=[args.inputs/f'frame_{s}.json' for s in SEEDS];ctls=[args.control/p.name for p in paths]
    assert all(p.is_file() for p in paths+ctls)
    files=[JOB/n for n in ('hull_hard.py','hull_hard_design.md','hull_hard_trial.py','hull_search.py','hull_chip.py','hull_history.py')]
    hashed={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.out/'freeze.json').write_text(json.dumps(dict(source=hashed,finite=finite(),controls={
        p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ctls}),indent=2))
    rows=[];control=[];mats=None
    for path,other in zip(paths,ctls,strict=True):
        r=json.loads(path.read_bytes());c=json.loads(other.read_bytes());control.append(c)
        if r['eligible']:
            model,_=geometry(r['seed']);s,labels=make_frame(model,r['seed'],0)
            assert labels==r['labels'] and input_snapshot(s)==r['source']
            if mats is None:
                tic=time.perf_counter();mats=ChipRows(model.code);setup=time.perf_counter()-tic
            row=frame(r,c,s,mats)
        else:
            row=dict(seed=r['seed'],eligible=False,base=c['base'])
        (args.out/path.name).write_text(json.dumps(row,allow_nan=False));rows.append(row)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in hashed.items())
    out=aggregate(rows,control,setup)
    (args.out/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(dict(gates=out['gates'],coverage=out['coverage'])))

if __name__=='__main__':
    main()
