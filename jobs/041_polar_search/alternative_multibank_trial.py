"""Blind multibank XOR proposals, paired complete refit and conventional controls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from alternative_development import BASE,HISTORY,ROOT
from alternative_multibank import placements
from alternative_receiver import inner,wide,post
from alternative_sparse_packed import packed_winner
from alternative_sparse_cache import prefix
from legal_repair import metrics,input_snapshot
from rollback_frames import geometry,make_frame

NAMES=('incumbent','raw128','ordinary512','sparse','ordinary4096','union512')


def finish(s,old,controls=True):
    start=time.perf_counter();probes,fit=placements(s,old);h=s.k-fit.total()
    cost=Counter(context=time.perf_counter()-start);calls=[]
    common=[];sources={k:[] for k in NAMES}
    for j,(p,llr,v) in enumerate(probes):
        if h==1 and not j:
            t=time.perf_counter();common=wide(s,p,llr);cost['shared_wide']+=time.perf_counter()-t
        order=['sparse','ordinary512','ordinary4096'] if controls else ['sparse']
        shift=(p+j)%len(order);diag={}
        for n in order[shift:]+order[:shift]:
            if n=='sparse':
                t=time.perf_counter();paths,raw=inner(s,p,llr);cost['raw']+=time.perf_counter()-t
                t=time.perf_counter();best,score,diag=packed_winner(s.model.code,llr,paths)
                cost['join_score']+=time.perf_counter()-t;penalty=s.model.amplitudes[p]@s.model.amplitudes[p]/(2*v)+s.model.B*np.log(2.)-np.log(h)
                admitted=[] if score is None or score<=penalty else [s.model.word(p,best)]
                sources['sparse'].extend(raw+admitted);sources['raw128'].extend(raw);sources['union512'].extend(admitted)
            elif n=='ordinary512':
                t=time.perf_counter();medium=wide(s,p,llr,512);cost['ordinary512']+=time.perf_counter()-t
                sources[n].extend(medium);sources['union512'].extend(medium)
            elif h!=1 or j:
                t=time.perf_counter();large=wide(s,p,llr);cost['ordinary4096']+=time.perf_counter()-t;sources[n].extend(large)
        calls.append(dict(p=p,sha=hashlib.sha256(llr.tobytes()).hexdigest(),raw=raw,admitted=admitted,score=score,
                          margin=None if score is None else float(score-penalty),counts=diag['combinations']))
    arms={}
    for n in (NAMES if controls else ['sparse']):
        if not probes:
            a=Counter(dict(old['action']));bank=old['bank'];fresh=[]
        else:
            t=time.perf_counter();a,detail=post(s,old,fit,common+sources[n]);cost['post_'+n]=time.perf_counter()-t
            bank=detail['bank'];fresh=detail['new_ids'];a=Counter(a)
        arms[n]=dict(output=sorted(a.items()),bank=sorted(bank),new=fresh)
    return arms,calls,dict(cost)


def run(scenario):
    t=time.perf_counter()
    from framework.polar_count_growth import run as base
    action,old=base(scenario);old['action']=sorted(action.items())
    arms,calls,cost=finish(scenario,old,False)
    return dict(arms['sparse']['output']),{**old,'terminal_queries':calls,'terminal_cost':cost,'final_bank':arms['sparse']['bank'],
                                           'total_seconds':time.perf_counter()-t}


def observe(seed,src=None):
    if src:
        fname=f'frame_{seed}.json'
        d=json.loads((BASE/'count_growth/main'/fname).read_bytes());old=d['arms']['count_growth'];truth=Counter(d['labels'])
        frozen=json.loads((src/fname).read_bytes());h=frozen['h'];prefix_seconds=None
        if not h:
            arms={n:{**metrics(Counter(dict(old['action'])),truth),'bank_misses':sum(c for w,c in truth.items() if w not in old['bank']),
                      'output':old['action'],'new':[]} for n in NAMES}
            return dict(seed=seed,h=0,arms=arms,calls=[],cost={})
        s,labels=make_frame(geometry(seed)[0],seed,0);assert labels==d['labels'] and input_snapshot(s)==d['input_snapshot']
    else:
        s,labels=make_frame(geometry(seed)[0],seed,0);truth=Counter(labels)
        from framework.polar_count_growth import run as base
        action,old=base(s);old['action']=sorted(action.items());prefix_seconds=old['total_seconds']
        h=s.k-sum(v for _,v in old['cancellation_action']);frozen=None
    arms,calls,cost=finish(s,old)
    if frozen:
        assert [(c['p'],c['sha'],c['counts'],c['raw']) for c in calls]==[(c['p'],c['raw_input'],c['counts'],c['raw_ids']) for c in frozen['calls']]
        if h==1:
            hist=json.loads((HISTORY/'hull_scl'/fname).read_bytes())
            assert dict(arms['incumbent']['output'])==dict(hist['arms']['wide']['action'])
        else:assert dict(arms['incumbent']['output'])==dict(old['action'])
    for a in arms.values():
        a.update(metrics(Counter(dict(a['output'])),truth));bank=set(a.pop('bank'))
        a['bank_misses']=sum(c for w,c in truth.items() if w not in bank);a['new_true']=sorted(set(a['new'])&set(truth))
    return dict(seed=seed,h=h,arms=arms,calls=calls,cost=cost,prefix_seconds=prefix_seconds)


def summary(rows):
    totals={n:{k:sum(r['arms'][n][k] for r in rows) for k in ('misses','false','bank_misses')} for n in NAMES}
    cost=sum((Counter(r['cost']) for r in rows),Counter())
    diff={}
    for n in NAMES:
        d=[r['arms'][n]['misses']-r['arms']['sparse']['misses'] for r in rows]
        diff[n]=dict(net=sum(d),wins=sum(i>0 for i in d),losses=sum(i<0 for i in d),leave_best=sum(d)-max(d),
                     extra_false=totals['sparse']['false']-totals[n]['false'])
    extra={}
    for n in ('sparse','ordinary512','ordinary4096','raw128','union512'):
        pre={'sparse':cost['raw']+cost['join_score'],'ordinary512':cost['ordinary512'],'ordinary4096':cost['ordinary4096'],
             'raw128':cost['raw'],'union512':cost['raw']+cost['join_score']+cost['ordinary512']}[n]
        extra[n]=pre+max(0.,cost['post_'+n]-cost['post_incumbent'])
    success=all(d['net']>=2 and d['wins']>=2 and d['leave_best']>0 and d['extra_false']<=d['net'] for d in
                (diff['incumbent'],diff['ordinary512'])) and extra['sparse']<=2.*extra['ordinary512']
    return dict(frames=len(rows),queried=sum(bool(r['calls']) for r in rows),calls=sum(len(r['calls']) for r in rows),totals=totals,
                admission=sum(bool(c['admitted']) for r in rows for c in r['calls']),diff=diff,total_cost=dict(cost),incremental=extra,passes=success)


def trial(out,screen,start,stop):
    out.mkdir(parents=True,exist_ok=True);here=Path(__file__).parent
    names=['alternative_multibank_design.md','alternative_multibank.py','alternative_sparse_packed.py',Path(__file__).name]
    record=json.dumps({n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in names},sort_keys=True)
    f=out/'freeze.json'
    if f.exists() and f.read_text()!=record:raise ValueError('Frozen source changed')
    f.write_text(record)
    if screen:
        assert json.loads((screen/'summary.json').read_bytes())['passes']
        assert (start,stop)==(7101,7229)
    else:
        assert 972065<=start<stop<=972129
        assert json.loads((ROOT/'results/dec35_search_study/alternative/multibank_trial/summary.json').read_bytes())['passes']
    for seed in range(start,stop):
        f=out/f'frame_{seed}.json'
        if not f.exists(): f.write_text(json.dumps(observe(seed,screen)))
    if screen:
        data=[json.loads((out/f'frame_{i}.json').read_bytes()) for i in range(7101,7229)]
        ans=summary(data);(out/'summary.json').write_text(json.dumps(ans,indent=2));print(ans)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--screen',type=Path)
    ap.add_argument('--start',type=int,default=7101);ap.add_argument('--stop',type=int,default=7229);ap.add_argument('--summary',action='store_true')
    a=ap.parse_args()
    if a.summary:
        rows=[json.loads((a.out/f'frame_{i}.json').read_bytes()) for i in range(972065,972129)]
        result={k:summary(r) for k,r in [('first32',rows[:32]),('next32',rows[32:]),('pooled',rows)]}
        (a.out/'summary.json').write_text(json.dumps(result,indent=2));print(result)
    else:trial(a.out,a.screen,a.start,a.stop)
