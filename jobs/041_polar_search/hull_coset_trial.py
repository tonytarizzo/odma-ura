"""Paired terminal tests for the majority-mass error mask cover."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_chip import ChipRows
from hull_coset import query,finite
from hull_history import ROOT
from legal_repair import SEEDS,metrics
from baselines.polar import PolarCode
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry,make_frame

JOB=Path(__file__).resolve().parent


def frame(r,ctl,s,mats):
    fit=Counter(dict(r['fit']));truth=Counter(r['labels']);model=s.model
    bank=CountBank(s,r['bank']);raw=s.y-bank.matrix@bank.vector(fit)
    p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)));llr,_=cavity_query(s,fit,raw,p)
    assert hashlib.sha256(llr.tobytes()).hexdigest()==ctl['llr_sha256']==r['llr_sha256']
    ordinary=ctl['read']['ordinary'];arms={};proposals={};search={}
    start=time.perf_counter()
    c=PolarCode(model.b,model.code.n,model.code.crc_bits,1024)
    arms['o1024']=[model.word(p,x) for x in c.decode_list(llr)[0]]
    search['o1024']=time.perf_counter()-start
    for mode in ('weighted','hamming'):
        tic=time.perf_counter()
        result=query(s,p,llr,mats,mode);search[mode]=time.perf_counter()-tic
        selected=result['selected']
        arms.update({mode:selected,'narrow_'+mode:list(dict.fromkeys(ordinary['o128']+selected)),
                     'wide_'+mode:list(dict.fromkeys(ordinary['o4096']+selected))})
        for name,orig in [('narrow','o128'),('wide','o4096')]:
            search[name+'_'+mode]=search[mode]+ctl['read']['charged'][orig]
        masked=set(result['masks']);chosen=result['chosen'];hard=result['hard']
        in_section=[]
        for word in ctl['missing']:
            payload=np.array([int(i) for i in format(word%(1<<model.b),f'0{model.b}b')],np.uint8)[None]
            errors=model.code.encode(payload)[0,chosen]^hard
            if sum(int(bit)<<i for i,bit in enumerate(errors)) in masked:
                in_section.append(word)
        result['contains']=in_section
        assert (set(result['ids'])&set(ctl['missing']))<=set(in_section)
        proposals[mode]=result
    e={}
    for name,ids in arms.items():
        tic=time.perf_counter()
        work=CountBank(s,r['bank']);new,_=work.extend(ids)
        state,meta=work.refit(fit) if new else (fit,None)
        assert not meta or meta['converged']
        action,_=support_completion(s,state,work.words)
        watch=time.perf_counter()-tic
        e[name]=dict(action=sorted(action.items()),added_true=sorted(truth.keys()&set(new)),added_false=sorted(set(new)-truth.keys()),
                     post_seconds=watch,**metrics(action,truth))
    return dict(seed=r['seed'],eligible=True,proposals=proposals,arms=e,search=search,missing=ctl['missing'],
                has_correct_fit=ctl['correct_fit'],llr_sha256=ctl['llr_sha256'])


def aggregate(rows,control,setup):
    elig=[r for r in rows if r['eligible']]
    keys=list(elig[0]['arms']);t={};cost={}
    for name in keys:
        vals=[r['arms'][name] if r['eligible'] else r['base'] for r in rows]
        t[name]={k:sum(v[k] for v in vals) for k in ('misses','false')}
        q=sum(r['search'][name] for r in elig);read=sum(r['arms'][name]['post_seconds'] for r in elig)
        total=q+read+sum(c['terminal_setup'] for c in control if c['eligible'])+(0 if name=='o1024' else setup)
        cost[name]=dict(search=q,post=read,total=total)
    ctrl={}
    for name in ['o128','o512','o4096','narrow_majority','narrow_full','wide_majority','wide_full']:
        vals=[r['endpoints'][name] if r['eligible'] else r['base'] for r in control]
        t[name]={k:sum(v[k] for v in vals) for k in ('misses','false')}
        q=sum(r['read']['charged'][name] for r in control if r['eligible'])
        read=sum(r['endpoints'][name]['post_seconds'] for r in control if r['eligible'])
        cost[name]=dict(search=q,post=read,total=q+read+sum(z['terminal_setup'] for z in control if z['eligible'])+
                        (setup if 'majority' in name else 0.))
    def comp(a,b):
        gains=[]
        for r,c in zip(rows,control,strict=True):
            if r['eligible']:
                av=r['arms'][a];bv=(r['arms'] if b in keys else c['endpoints'])[b]
                gains.append(bv['misses']-av['misses'])
            else:gains.append(0)
        g=sum(gains);w=sum(x>0 for x in gains);f=t[a]['false']-t[b]['false']
        return dict(gain=g,wins=w,ties=gains.count(0),losses=sum(x<0 for x in gains),leave_best=g-max(gains),extra_false=f,
                    gate=g>=2 and w>=2 and g>max(gains) and f<=g)
    comparisons={};gates={}
    for sel in ['narrow','wide']:
        key=sel+'_weighted'
        base=['o512','narrow_majority','narrow_full'] if sel=='narrow' else ['o4096','wide_majority','wide_full']
        comparisons[sel]={n:comp(key,n) for n in base+[sel+'_hamming','o1024']}
        cost_gate=cost[key]['total']<=cost['o4096']['total'] if sel=='narrow' else cost[key]['total']-cost['o4096']['total']<=.5*cost['o4096']['search']
        gates[sel]=dict(capability=all(comparisons[sel][k]['gate'] for k in base) and cost_gate,
                        weighted_specific=comparisons[sel][sel+'_hamming']['gate'],cost_gate=cost_gate)
    cover={}
    for key in ['weighted','hamming']:
        props=[r['proposals'][key] for r in elig]
        retained=sum(len(set(r['missing'])&set(z['ids'])) for z,r in zip(props,elig,strict=True))
        cover[key]=dict(contains=sum(len(z['contains']) for z in props),in_list=retained,
                        selected_true=sum(len(set(r['missing'])&set(z['selected'])) for z,r in zip(props,elig,strict=True)),
                        rank=np.quantile([len(z['chosen']) for z in props],[0,.5,1]).tolist(),
                        mass=np.quantile([z['mass'] for z in props],[0,.5,1]).tolist())
    return dict(frames=len(rows),eligible=len(elig),totals=t,costs=cost,comparisons=comparisons,gates=gates,cover=cover)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--control',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    paths=[args.inputs/f'frame_{s}.json' for s in SEEDS];ctls=[args.control/p.name for p in paths]
    assert all(p.is_file() for p in paths+ctls)
    files=[JOB/n for n in ('hull_coset.py','hull_coset_design.md','hull_coset_trial.py','hull_search.py','hull_chip.py','hull_history.py')]
    freeze={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.out/'freeze.json').write_text(json.dumps(dict(source=freeze,finite=finite(),controls={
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
        (args.out/path.name).write_text(json.dumps(row,allow_nan=False))
        rows.append(row)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in freeze.items())
    result=aggregate(rows,control,setup)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(dict(gates=result['gates'],cover=result['cover'])))

if __name__=='__main__':
    main()
