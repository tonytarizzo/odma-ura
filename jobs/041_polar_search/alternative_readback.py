"""Standalone timing and complete paired whole-receiver readback for the multiple-placement trial."""
import argparse
import hashlib
from collections import Counter
import json
import math
from pathlib import Path
import time
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
for directory in (ROOT,ROOT/'jobs/041_polar_search',ROOT/'jobs/040_polar_repair',ROOT/'jobs/037_polar_tractable'):
    if str(directory) not in sys.path:sys.path.insert(0,str(directory))

from alternative_multibank import placements
from alternative_receiver import context,inner,post,wide
from alternative_sparse_packed import packed_winner
from framework.polar_count_growth import run as count_growth
from rollback_frames import geometry,make_frame

MODES=('incumbent','ordinary512','sparse','ordinary4096')


def run(scenario, *, mode='sparse'):
    if mode not in MODES:raise ValueError('Unknown terminal mode')
    if mode=='incumbent':
        from framework.polar_terminal_query import run as single_wide
        t=time.perf_counter();out,meta=single_wide(scenario,selector='magnitude')
        elapsed=time.perf_counter()-t
        return out,{**meta,'prefix_seconds':elapsed-meta['terminal_seconds'],'whole_seconds':elapsed,
                    'terminal_calls':{'4096':1} if meta['terminal_query'] is not None else {}}
    t=time.perf_counter();out,meta=count_growth(scenario);prefix_seconds=time.perf_counter()-t
    fit=Counter(dict(meta['cancellation_action']));h=scenario.k-fit.total();calls=Counter();ids=[]
    if h>0 and (mode!='incumbent' or h==1):
        if mode=='incumbent':
            p,llr,fit=context(scenario,meta);probes=[(p,llr,scenario.noise_var)]
        else:probes,fit=placements(scenario,meta)
        for i,(p,llr,v) in enumerate(probes):
            first_wide=h==1 and not i
            if first_wide or mode=='ordinary4096':
                ids+=wide(scenario,p,llr);calls['4096']+=1
            if mode=='ordinary512':
                ids+=wide(scenario,p,llr,512);calls['512']+=1
            if mode=='sparse':
                paths,raw=inner(scenario,p,llr);calls['128']+=1;ids+=raw
                best,score,_=packed_winner(scenario.model.code,llr,paths);calls['sparse']+=1
                amp=scenario.model.amplitudes[p]
                penalty=amp@amp/(2*v)+scenario.model.B*np.log(2.)-np.log(h)
                if score is not None and score>penalty:ids.append(scenario.model.word(p,best))
        out,detail=post(scenario,meta,fit,ids)
        meta.update(detail)
    return out,{**meta,'prefix_seconds':prefix_seconds,'terminal_calls':dict(calls),'whole_seconds':time.perf_counter()-t}


def standalone(out):
    out.mkdir(parents=True,exist_ok=True)
    for seed in range(972065,972073):
        file=out/f'frame_{seed}.json'
        if file.exists():continue
        s,labels=make_frame(geometry(seed)[0],seed,0);r={}
        shift=(seed-972065)%len(MODES)
        for n in MODES[shift:]+MODES[:shift]:
            out_count,meta=run(s,mode=n)
            r[n]=dict(output=sorted(out_count.items()),whole_seconds=meta['whole_seconds'],prefix_seconds=meta['prefix_seconds'],
                      terminal_calls=meta['terminal_calls'])
        file.write_text(json.dumps(r))


def verify_incumbent(out):
    # Independent timing of the existing single-query entrypoint, which reuses its CountBank across query and refit.
    for seed in range(972065,972073):
        s,_=make_frame(geometry(seed)[0],seed,0)
        result,meta=run(s,mode='incumbent')
        (out/f'original_{seed}.json').write_text(json.dumps(dict(output=sorted(result.items()),whole_seconds=meta['whole_seconds'],
                                   prefix_seconds=meta['prefix_seconds'],terminal_calls=meta['terminal_calls'])))


def aggregate(root,timing):
    rows=[json.loads((root/f'frame_{seed}.json').read_bytes()) for seed in range(972065,972129)]
    comp={}
    for name,x in [('first32',rows[:32]),('next32',rows[32:]),('pooled64',rows)]:
        total={n:sum(r['arms'][n]['misses'] for r in x) for n in MODES}
        false={n:sum(r['arms'][n]['false'] for r in x) for n in MODES}
        whole=Counter();append=Counter();deltas={}
        for r in x:
            c=Counter(r['cost']);h=r['h']
            for n in MODES:
                endpoint=0.
                if n=='incumbent' and h==1: endpoint=c['context']+c['shared_wide']+c['post_incumbent']
                if n!='incumbent' and h>0:
                    operation=c['raw']+c['join_score'] if n=='sparse' else c[n]
                    endpoint=c['context']+c['shared_wide']+operation+c['post_'+n]
                whole[n]+=r['prefix_seconds']+endpoint;append[n]+=endpoint
        for n in MODES:
            d=[r['arms'][n]['misses']-r['arms']['ordinary4096']['misses'] for r in x]
            deltas[n]=dict(net=sum(d),wins=sum(z>0 for z in d),losses=sum(z<0 for z in d),leave_best=sum(d)-max(d),
                           extra_false=false['ordinary4096']-false[n])
        comp[name]=dict(frames=len(x),misses=total,false=false,whole=dict(whole),terminal=dict(append),wide_gain=deltas)
    # Whole frames are the sampling units. Stratify bootstrap resamples by the two independent cohorts.
    rng=np.random.default_rng(411218);boot=[]
    for half in (rows[:32],rows[32:]):boot.append(rng.integers(0,len(half),size=(10000,len(half))))
    comp['paired_uncertainty']={}
    for cur,ref in [('sparse','ordinary512'),('sparse','incumbent'),('ordinary4096','incumbent'),('ordinary4096','sparse')]:
        delta=np.array([r['arms'][ref]['misses']-r['arms'][cur]['misses'] for r in rows],int)
        replicates=sum(half[pick].sum(axis=1) for half,pick in zip((delta[:32],delta[32:]),boot,strict=True))/64
        wins=int((delta>0).sum());nonzero=int((delta!=0).sum())
        p=sum(math.comb(nonzero,j) for j in range(wins,nonzero+1))/(2**nonzero)
        comp['paired_uncertainty'][cur+'_vs_'+ref]=dict(mean_saved_per_frame=float(delta.mean()),
            percentile_95_per_frame=np.percentile(replicates,[2.5,97.5]).tolist(),one_sided_sign_p=p)
    comp['wider_gate']=all(comp[g]['wide_gain'][n]['net']>0 for g in ('first32','next32') for n in MODES if n!='ordinary4096')
    comp['wider_gate'] &= all(v['wins']>=2 and v['leave_best']>0 and v['extra_false']<=v['net']
                               for n,v in comp['pooled64']['wide_gain'].items() if n!='ordinary4096')
    comp['wider_gate'] &= comp['pooled64']['whole']['ordinary4096']<=2*comp['pooled64']['whole']['incumbent']
    wall=Counter();prefix=Counter();matched_incumbent_wall=0.
    for i,r in enumerate(rows[:8]):
        a=json.loads((timing/f"frame_{r['seed']}.json").read_bytes())
        original=json.loads((timing/f"original_{r['seed']}.json").read_bytes())
        assert dict(original['output'])==dict(a['incumbent']['output'])
        matched_incumbent_wall+=a['incumbent']['whole_seconds']
        a['incumbent']=original
        for n in MODES:
            assert dict(a[n]['output'])==dict(r['arms'][n]['output'])
            wall[n]+=a[n]['whole_seconds'];prefix[n]+=a[n]['prefix_seconds']
    physical=hashlib.sha256();rep_patterns=rep_messages=evaluations=0
    for r in rows:
        s,labels=make_frame(geometry(r['seed'])[0],r['seed'],0);truth=Counter(labels)
        physical.update(s.y.tobytes())
        rep_patterns+=int(len({s.model.split(w)[0] for w in labels})<len(labels))
        rep_messages+=int(len(truth)<len(labels))
        for arm in r['arms'].values():
            counts=Counter(dict(arm['output']))
            assert all(isinstance(k,int) and 0<=k<1<<s.model.B and isinstance(v,int) and v>0 for k,v in counts.items())
            assert counts.total()<=s.k and (counts-truth).total()==arm['false'] and (truth-counts).total()==arm['misses']
            evaluations+=1
    comp['source_audit']=dict(frames=len(rows),action_metrics=evaluations,rows_with_repeated_patterns=rep_patterns,
                              rows_with_repeated_messages=rep_messages,regenerated_observations_sha256=physical.hexdigest())
    comp['standalone8']=dict(arms_matched=8*len(MODES),wall_seconds=dict(wall),prefix_seconds=dict(prefix),
                             rotated_equivalent_incumbent_seconds=matched_incumbent_wall)
    (root/'whole_readback.json').write_text(json.dumps(comp,indent=2));print(json.dumps(comp,indent=2))


def verify_scan(args):
    root,seed=args
    from framework.polar_terminal_scan import run as scan
    s,_=make_frame(geometry(seed)[0],seed,0)
    output,meta=scan(s)
    paired=json.loads((root/f'frame_{seed}.json').read_bytes())
    assert meta['complete'] and dict(paired['arms']['ordinary4096']['output'])==output
    assert [v['pattern'] for v in meta['terminal_queries']]==[v['p'] for v in paired['calls']]
    assert sorted(meta.get('terminal_new_ids',[]))==sorted(paired['arms']['ordinary4096']['new'])
    return dict(seed=seed,matched=True,whole_seconds=meta['total_seconds'],terminal_seconds=meta['terminal_seconds'],
                queries=len(meta['terminal_queries']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--paired',type=Path)
    ap.add_argument('--verify-incumbent',action='store_true')
    ap.add_argument('--verify-scan',action='store_true');ap.add_argument('--workers',type=int,default=1)
    a=ap.parse_args()
    if a.verify_scan:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as pool: rows=list(pool.map(verify_scan,((a.out,i) for i in range(972065,972129))))
        (a.out/'framework_scan.json').write_text(json.dumps(dict(rows=rows,whole_seconds=sum(r['whole_seconds'] for r in rows),
            terminal_seconds=sum(r['terminal_seconds'] for r in rows),sources={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
            for n in ['framework/polar_terminal_scan.py','framework/polar_count_growth.py']}),indent=2))
    elif a.verify_incumbent:verify_incumbent(a.out)
    elif a.paired:aggregate(a.paired,a.out)
    else:standalone(a.out)
