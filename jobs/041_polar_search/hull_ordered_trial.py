"""Physical reconstruction and full count readout of the ordered basis discrepances."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hull_history import ROOT
from hull_search import equations,raw
from hull_ordered import errors,finite
from hull_tree_trial import endpoint,observed_input
from alternative_join import parameterize,projected
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry,make_frame
from legal_repair import SEEDS

JOB=Path(__file__).resolve().parent


def query(s,p,llr,learnt):
    model=s.model;c=model.code;tic=time.perf_counter()
    paths=raw(model,llr,128) if learnt else None
    rules=equations(c,paths)
    if rules is None:return dict(ids=[],selected=[],best=None,score_count=0,certified=False,seconds=time.perf_counter()-tic)
    anchor,basis=parameterize(c,rules);proj=projected(c,anchor,basis,llr,0)
    sel=proj['sel'];hard=(proj['fields'][sel]<0).astype(np.uint8)
    masks,_,frontier=errors(abs(proj['fields'][sel]),4096);dim=len(sel)
    buf=b''.join(z.to_bytes((dim+7)//8,'little') for z in masks)
    eps=np.unpackbits(np.frombuffer(buf,np.uint8).reshape(len(masks),-1),axis=1,bitorder='little')[:,:dim]
    payload=((eps^hard)@((proj['inv']@basis)&1))%2^anchor
    score=np.empty(len(payload));ids=[model.word(p,v) for v in payload]
    for idx in range(0,len(score),512):
        enc=c.encode(payload[idx:idx+512])
        score[idx:idx+len(enc)]=.5*np.einsum('ij,j->i',1.-2.*enc,llr)
    i=int(np.argmax(score));amp=model.amplitudes[p];best=float(score[i]-.5*(amp@amp)/s.noise_var-model.B*np.log(2.))
    regret=.5*(proj['constant']+abs(proj['fields']).sum())-score[i]
    if regret < -1e-9:raise ArithmeticError('Physical field exceeds independent-group upper bound')
    cert=frontier is None or regret+1e-8<frontier
    return dict(ids=ids,selected=[ids[i]] if best>0 else [],best=best,score_count=len(ids),certified=bool(cert),
                best_regret=float(regret),frontier=frontier,seconds=time.perf_counter()-tic)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['inputs','chip','ordered','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    files=[JOB/n for n in ['hull_ordered_design.md','hull_ordered.py','hull_ordered_trial.py','hull_tree_trial.py','alternative_join.py']]
    digest={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (a.out/'freeze.json').write_text(json.dumps(dict(source=digest,finite=finite()),indent=2));rows=[]
    for seed in SEEDS:
        name=f'frame_{seed}.json';r,c,b=(json.loads((v/name).read_bytes()) for v in [a.inputs,a.chip,a.ordered])
        row=dict(seed=seed,eligible=r['eligible'],base=c['base'])
        if r['eligible']:
            m,_=geometry(seed);s,labels=make_frame(m,seed,0)
            assert labels==r['labels'] and input_snapshot(s)==r['source']
            p,llr,ts=observed_input(s,r);arms={};work={};pools={};o=c['read']['ordinary']
            for sec,learn in [('hull',True),('crc',False)]:
                out=query(s,p,llr,learn);ids=out.pop('ids')
                assert len(set(ids))==len(ids) and set(ids)&set(c['missing'])=={v['word'] for v in b[sec]['covered']}
                out['returned']=sorted(set(ids)&set(c['missing']));out['ids_digest']=hashlib.sha256(str(ids).encode()).hexdigest()
                pools[sec]=out
                for mode,k in [('narrow','o128'),('wide','o4096')]:
                    arm=mode+'_'+sec;arms[arm]=endpoint(s,r,list(dict.fromkeys(o[k]+out['selected'])))
                    work[arm]=out['seconds']+c['read']['charged'][k]
            for k in ['o512','o4096','narrow_full','wide_full']:
                arms[k]=c['endpoints'][k];work[k]=c['read']['charged'][k]
            row.update(arms=arms,search=work,terminal_setup=ts,pools=pools,targets=c['missing'])
        (a.out/name).write_text(json.dumps(row,allow_nan=False));rows.append(row)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in digest.items())
    elig=[r for r in rows if r['eligible']];cost={};tot={}
    for key in elig[0]['arms']:
        vals=[r['arms'][key] if r['eligible'] else r['base'] for r in rows]
        tot[key]={m:sum(v[m] for v in vals) for m in ['misses','false']}
        q=sum(r['search'][key] for r in elig);post=sum(r['arms'][key]['post_seconds'] for r in elig)
        cost[key]=dict(search=q,post=post,total=q+post+sum(r['terminal_setup'] for r in elig))
    def compare(a,b):
        diff=[r['arms'][b]['misses']-r['arms'][a]['misses'] if r['eligible'] else 0 for r in rows]
        g=sum(diff);win=sum(z>0 for z in diff);f=tot[a]['false']-tot[b]['false']
        return dict(saved=g,win=win,ties=diff.count(0),loss=sum(z<0 for z in diff),leave_best=g-max(diff),extra_false=f,
                    passes=g>=2 and win>=2 and g>max(diff) and f<=g)
    gates={};contr={}
    for mode,ref in [('narrow','o512'),('wide','o4096')]:
        key=mode+'_hull';refs=[ref,mode+'_full',mode+'_crc'];contr[key]={r:compare(key,r) for r in refs}
        cap=cost[key]['total']<=cost['o4096']['total'] if mode=='narrow' else cost[key]['total']-cost['o4096']['total']<=.5*cost['o4096']['search']
        gates[key]=dict(accuracy=all(v['passes'] for v in contr[key].values()),cost=cap)
    certs={k:sum(r['pools'][k]['certified'] for r in elig) for k in ['crc','hull']}
    out=dict(totals=tot,costs=cost,gates=gates,pairs=contr,numerical_ml=certs)
    (a.out/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':
    main()
