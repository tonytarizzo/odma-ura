"""One predeclared Gaussian deletion alarm on an already saturated count fit."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri
from bank_challenge import BASE, CountBank, PolarCode, cavity_query, geometry, input_snapshot, make_frame, odds, score, support_completion


def finite():
    rng=np.random.default_rng(400615)
    for _ in range(64):
        phi=rng.normal(size=(4,9)); fit=np.array([2,0,1,3])
        w,v=rng.choice(4,2,replace=False)
        if not fit[w]: w,v=v,w
        variance=np.exp(rng.normal())
        obs=rng.normal(size=9)
        residual=obs-fit@phi
        alternative=fit.copy(); alternative[w]-=1; alternative[v]+=1
        change=phi[v]-phi[w]
        proposed=(residual@change-change@change/2)/variance+np.log(fit[w]/(fit[v]+1))
        def logpost(a):
            r=obs-a@phi
            return -r@r/(2*variance)-sum(math.lgamma(int(c)+1) for c in a)
        np.testing.assert_allclose(proposed,logpost(alternative)-logpost(fit),atol=2e-12)
        np.testing.assert_allclose(obs-alternative@phi,residual-change,atol=1e-13)
    return 64


def load(folder,seed):
    file=folder/f'frame_{seed}.json'
    data=json.loads(file.read_bytes())
    return data,data['arms']['count_growth'],hashlib.sha256(file.read_bytes()).hexdigest()


def reachable(fit,truth,bank):
    excess=fit-truth; missing=truth-fit
    return {word:sorted(target for target in missing if target not in bank and target>>87==word>>87) for word in excess}


def classify(folder,seeds):
    rows=[]
    for seed in seeds:
        saved,old,sha=load(folder,seed)
        fit=Counter(dict(old['cancellation_action']))
        labels=saved['labels']
        assert saved['seed']==seed and old['meta']['complete'] and len(labels)==100
        row=dict(seed=seed,fitted=fit.total(),sha256=sha,saturated=fit.total()==100)
        if row['saturated']:
            truth=Counter(labels); bank=set(old['bank'])
            assert fit==Counter(dict(old['action']))
            targets=reachable(fit,truth,bank)
            row.update(incumbent=score(fit,bank,truth),excess=sorted((fit-truth).items()),eligible_centres={w:vs for w,vs in targets.items() if vs})
        rows.append(row)
    return rows


def observe(seed,folder,search):
    saved,old,_=load(folder,seed)
    fit=Counter(dict(old['cancellation_action']))
    bankids=set(old['bank'])
    model,_=geometry(seed)
    s,labels=make_frame(model,seed,0)
    assert input_snapshot(s)==saved['input_snapshot'] and labels==saved['labels'] and fit.total()==s.k
    t0=time.perf_counter()
    bank=CountBank(s,bankids); raw=s.y-bank.matrix@bank.vector(fit)
    deletion={}; signed={}
    free=np.array([bool(key) for key in model.keys])
    for w in fit:
        idx,phi=bank.atoms[w]
        deletion[w]=float(-raw[idx]@phi/np.sqrt(s.noise_var*(phi@phi)))
        signed[w]=odds((raw[idx]+phi)[free],phi[free],s.noise_var)
    ranked=sorted(fit,key=lambda w:(-deletion[w],w))
    signed_rank=sorted(fit,key=lambda w:(signed[w],w))
    choice=ranked[0]; thresh=float(ndtri(1-.05/s.k))
    fired=deletion[choice]>thresh
    result=dict(word=choice,trigger=fired,threshold=thresh,D=deletion[choice],ranked=ranked,signed_rank=signed_rank,
                scan_seconds=time.perf_counter()-t0)
    if search and fired:
        t0=time.perf_counter()
        p,_=model.split(choice)
        llr,context=cavity_query(s,fit,raw,p,word=choice)
        assert context['variance']==s.noise_var
        payload,_=PolarCode(model.b,model.code.n,model.code.crc_bits,4096).decode_list(llr)
        ids=[model.word(p,row) for row in payload]; fresh,_=bank.extend(ids)
        new,stats=bank.refit(fit) if fresh else (fit,None)
        assert stats is None or stats['converged']
        out,_=support_completion(s,new,bank.words)
        result.update(query_ids=ids,new=fresh,output=score(out,set(bank.words),Counter(labels)),paid_seconds=time.perf_counter()-t0)
    return result


def run(out,confirm):
    if confirm:
        prev=json.loads(confirm.read_bytes())
        if prev['panel']!='development' or not prev.get('advance'):
            raise ValueError('Saturated development gate did not pass')
    folder=BASE/'count_growth'/('confirmation/complete_128' if confirm else 'main')
    first=7301 if confirm else 7101
    finite_checks=finite()
    rows=classify(folder,range(first,first+128))
    sat=[r for r in rows if r['saturated']]
    useful=[r for r in sat if r['eligible_centres']]
    correct=[r for r in sat if not r['excess']]
    meta=dict(finite=finite_checks,panel='confirmation' if confirm else 'development',frames=len(rows),saturated=len(sat),
              correct=len(correct),wrong=len(sat)-len(correct),oracle_pattern_frames=len(useful),
              oracle_patterns_gate=len(useful)>=2,advance=False,
              total_missed_saturated=sum(r['incumbent']['misses'] for r in sat))
    if meta['oracle_patterns_gate']:
        for row in sat:
            q=observe(row['seed'],folder,False)
            centres=row['eligible_centres']
            row['scan']=q
            row['viable']=q['word'] in centres
            row['viable_ranks']=[i for i,w in enumerate(q['ranked'],1) if w in centres]
            row['viable_signed_ranks']=[i for i,w in enumerate(q['signed_rank'],1) if w in centres]
        active=[r for r in sat if r['scan']['trigger']]
        calls=sum(r['viable'] for r in active); bad=sum(not r['excess'] for r in active)
        meta.update(triggered=len(active),correct_triggered=bad,ungated_ideal=sum(r['viable'] for r in sat),ideal_triggered=calls,
                    scan_seconds=sum(r['scan']['scan_seconds'] for r in sat),
                    selection_gate=calls>=2 and bad<=.10*len(correct))
        if meta['selection_gate']:
            for row in active:
                q=observe(row['seed'],folder,True)
                assert q['word']==row['scan']['word'] and q['ranked']==row['scan']['ranked'] and q['trigger']
                row['query']=q
            delta=[r['incumbent']['misses']-r['query']['output']['misses'] for r in active]
            false=sum(r['query']['output']['false']-r['incumbent']['false'] for r in active)
            meta.update(saved=sum(delta),wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta),false_added=false,
                        advance=sum(x>0 for x in delta)>=2 and sum(delta)-max(delta)>0 and false<=0)
    meta.update(rows=rows,design_sha256=hashlib.sha256(Path(__file__).with_name('guide_saturated_design.md').read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as stream: json.dump(meta,stream,indent=2)
    print({k:v for k,v in meta.items() if k!='rows'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--confirm',type=Path)
    args=parser.parse_args()
    run(args.out,args.confirm)
