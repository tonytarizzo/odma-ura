"""Budgeted local pair discovery using projected code-conditioned group scores, without an alphabet."""

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from diagnose_cell_joint_constraints import cell_scl, json_safe
from diagnose_cell_relational import cell_query, load_query, root_cell


def search(code, channels, keys, constraints, *, beam_width=4, list_width=128, query_cap=255, projected=True, observer_pair=None):
    if beam_width<1 or list_width<1 or query_cap<1:
        raise ValueError('Require positive fixed budgets')
    started=time.perf_counter(); root=root_cell(keys,code.payload_bits,constraints)
    pool={}; records=[]; trace=[]; work=Counter(); omitted=[]; first_discovery=None
    observed=None if observer_pair is None else (observer_pair[0]<<code.payload_bits)|observer_pair[1]

    def query(cell,depth):
        nonlocal first_discovery
        tick=time.perf_counter(); branch=cell_query(cell,channels,'difference')
        work['branch_factor_entries']+=branch['factor_entries']; work['branch_seconds']+=time.perf_counter()-tick
        pairs,metrics,meta=cell_scl(code,channels,cell,list_width,projected)
        work.update(meta['work']); work['query_seconds']+=meta['total_query_seconds']
        for pair,value in zip(pairs,-metrics):
            if pair in pool and abs(pool[pair]-value)>1e-8:
                raise AssertionError('Repeated pair acquired inconsistent original likelihood')
            pool[pair]=float(value)
        record=dict(index=len(records),depth=depth,path=cell.path,pairs=pairs,log_weights=(-metrics).tolist(),meta=meta)
        records.append(record)
        if first_discovery is None and observer_pair in pairs:
            first_discovery=dict(query=record['index']+1,depth=depth)
        return cell,branch,record

    beam=[query(root,0)]; root_upper=beam[0][2]['meta']['log_mass_upper']; upper=root_upper
    depth=0; reason='query_cap'
    while len(records)+2*len(beam)<=query_cap:
        if all(not branch['key'] for _,branch,_ in beam):
            reason='difference_resolved'; break
        children=[]
        for cell,branch,_ in beam:
            for value in (0,1):children.append(query(cell.split(branch['key'],value),depth+1))
        depth+=1
        children.sort(key=lambda row:(-row[2]['meta']['log_mass_lower'],row[0].path))
        if observed is not None:
            match=[i for i,(cell,_,_) in enumerate(children) if cell.contains(observed)]
            rank=match[0]+1 if match else None
            trace.append(dict(depth=depth,true_rank=rank,retained=rank is not None and rank<=beam_width,
                              queries=len(records),unique_pairs=len(pool)))
        omitted.extend(row[2]['meta']['log_mass_upper'] for row in children[beam_width:])
        beam=children[:beam_width]
        upper=min(upper,float(logsumexp([*omitted,*(row[2]['meta']['log_mass_upper'] for row in beam)])))
    pairs=sorted(pool,key=lambda pair:(-pool[pair],pair)); logs=[pool[pair] for pair in pairs]
    lower=float(logsumexp(logs)); denominator=root.free.bit_count()*math.log(2)
    if lower>upper+1e-8:raise AssertionError('Discovered physical mass exceeds a valid cover bound')
    return dict(beam_width=beam_width,list_width=list_width,query_cap=query_cap,queries=len(records),depth=depth,
        reason=reason,root_dimension=root.free.bit_count(),pairs=pairs,log_weights=logs,records=records,trace=trace,
        first_discovery=first_discovery,true_pair_rank=pairs.index(observer_pair)+1 if observer_pair in pool else None,
        log_mean_lower=lower-denominator,log_mean_upper=upper-denominator,work=dict(work),seconds=time.perf_counter()-started,
        projected=projected,posterior_mass_certified=False,whole_pair_context_supplied=True)


def component_mix(code, channels, pairs, logs, seeds=8):
    """Bounded post-query union, ranked only by each component's best physical pair score."""
    from framework.polar_tractable import bits
    if not pairs:
        return [],[],dict(seed_count=seeds,extra_pairs=0,reason='empty_generated_pool')
    maps=[{},{}]
    for pair,score in zip(pairs,logs):
        for j,w in enumerate(pair):maps[j][w]=max(maps[j].get(w,-math.inf),score)
    selected=[sorted(values,key=lambda w:(-values[w],w))[:seeds] for values in maps]
    extra=[(a,b) for a in selected[0] for b in selected[1]]
    coded=code.encode(np.array([[bits(a,code.payload_bits),bits(b,code.payload_bits)] for a,b in extra]))
    values=channels[np.arange(code.n)[None],(coded[:,0]<<1)|coded[:,1]].sum(1)
    merged={tuple(p):float(v) for p,v in zip(pairs,logs)}
    for pair,value in zip(extra,values):merged[pair]=float(value)
    order=sorted(merged,key=lambda p:(-merged[p],p))
    return order,[merged[p] for p in order],dict(seed_count=seeds,extra_pairs=len(extra))


def companion_mix(code, channels, pairs, logs, seeds=8):
    """Join each generated component to fixed-ranked companions; root role constraints must be separate."""
    from framework.polar_tractable import bits
    started=time.perf_counter(); channels=np.asarray(channels,dtype=float)
    if channels.shape!=(code.n,4) or not np.isfinite(channels).all() or seeds<1 or len(pairs)!=len(logs):
        raise ValueError('Require finite original four-state factors, positive seed count and aligned physical scores')
    if not pairs:
        return [],[],dict(seed_count=seeds,encoded_words=0,pair_products=0,interaction_entries=0,unique_pairs=0,
                          component_counts=[0,0],seconds=time.perf_counter()-started)
    best=[{},{}]
    for pair,score in zip(pairs,logs):
        for j,word in enumerate(pair):best[j][word]=max(best[j].get(word,-math.inf),score)
    words=[sorted(group,key=lambda word:(-group[word],word)) for group in best]
    signals=[1.-2.*code.encode(np.array([bits(word,code.payload_bits) for word in group])) for group in words]
    constant=channels.sum(1)/4
    first=(channels[:,0]+channels[:,1]-channels[:,2]-channels[:,3])/4
    second=(channels[:,0]-channels[:,1]+channels[:,2]-channels[:,3])/4
    interaction=(channels[:,0]-channels[:,1]-channels[:,2]+channels[:,3])/4
    fields=[signals[0]@first,signals[1]@second]
    pool={tuple(pair):float(score) for pair,score in zip(pairs,logs)}; products=0
    for left,right in ((len(words[0]),min(seeds,len(words[1]))),(min(seeds,len(words[0])),len(words[1]))):
        scores=constant.sum()+fields[0][:left,None]+fields[1][None,:right]
        scores+=(signals[0][:left]*interaction)@signals[1][:right].T; products+=left*right
        for i in range(left):
            for j in range(right):
                pair,value=(words[0][i],words[1][j]),float(scores[i,j])
                if pair in pool and abs(pool[pair]-value)>1e-8:
                    raise AssertionError('Factor expansion changed the original physical score')
                pool[pair]=value
    order=sorted(pool,key=lambda pair:(-pool[pair],pair))
    return order,[pool[pair] for pair in order],dict(seed_count=seeds,component_counts=list(map(len,words)),
        encoded_words=sum(map(len,words)),pair_products=products,interaction_entries=products*code.n,
        unique_pairs=len(pool),seconds=time.perf_counter()-started)


def conditional_candidates(code, channels, keys, constraints, *, list_width=128, seeds=8):
    """Keep all bounded conditional lists for fixed companions from one projected root list."""
    if list_width<1 or seeds<1:raise ValueError('Require positive list and companion budgets')
    started=time.perf_counter(); root=root_cell(keys,code.payload_bits,constraints)
    pairs,metrics,meta=cell_scl(code,channels,root,list_width,True)
    records=[dict(role=None,companion=None,pairs=pairs,log_weights=(-metrics).tolist(),meta=meta)]
    pool={pair:float(value) for pair,value in zip(pairs,-metrics)}; work=Counter(meta['work'])
    work['query_seconds']=meta['total_query_seconds']; best=[{},{}]
    for pair,value in pool.items():
        for j,word in enumerate(pair):best[j][word]=max(best[j].get(word,-math.inf),value)
    selected=[sorted(group,key=lambda word:(-group[word],word))[:seeds] for group in best]
    for role in (0,1):
        for companion in selected[role]:
            fixed=list(constraints)
            fixed[role]=tuple(fixed[role])+tuple((1<<j,(companion>>j)&1) for j in range(code.payload_bits))
            cell=root_cell(keys,code.payload_bits,fixed)
            found,costs,info=cell_scl(code,channels,cell,list_width,True)
            records.append(dict(role=role,companion=companion,pairs=found,log_weights=(-costs).tolist(),meta=info))
            work.update(info['work']);work['query_seconds']+=info['total_query_seconds']
            for pair,value in zip(found,-costs):
                if pair in pool and abs(pool[pair]-value)>1e-8:
                    raise AssertionError('Conditional completion changed the physical score')
                pool[pair]=float(value)
    order=sorted(pool,key=lambda pair:(-pool[pair],pair)); logs=[pool[pair] for pair in order]
    lower=float(logsumexp(logs));denominator=root.free.bit_count()*math.log(2)
    if lower>meta['log_mass_upper']+1e-8:raise AssertionError('Conditional union exceeded root mass bound')
    return dict(pairs=order,log_weights=logs,records=records,selected_companions=selected,queries=len(records),
        log_mean_lower=lower-denominator,log_mean_upper=meta['log_mass_upper']-denominator,
        work=dict(work),seconds=time.perf_counter()-started,whole_pair_context_supplied=True,
        posterior_mass_certified=False,source_dimension=root.free.bit_count())


def panel(out):
    out.mkdir(parents=True,exist_ok=False); (out/'sources').mkdir()
    cases=[('results/polar_cell_beam_2026-11-05_density_large','results/polar_cell_likelihood_2026-11-05_pair_large',4501,0),
           ('results/polar_cell_pair_replication_2026-11-05/query_source','results/polar_cell_pair_replication_2026-11-05/joint',4502,1)]
    files=[Path(__file__),Path(__file__).with_name('diagnose_cell_joint_constraints.py'),
           Path(__file__).with_name('diagnose_cell_relational.py'),ROOT/'tests/polar_cell_joint_constraints_test.py']
    design=dict(scope='Two supplied hard pair roots; receiver-only search, truth only evaluates outputs and survival.',
        cases=cases,beam_widths=[4,8],list_width=128,query_cap=255,root_control_width=32768,component_seeds=8,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        inputs_sha256={str(Path(p)/f):hashlib.sha256((ROOT/p/f).read_bytes()).hexdigest()
                       for source,lists,_,_ in cases for p,f in [(source,'frames.jsonl'),(lists,'cuts.jsonl')]})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for p in files:shutil.copy2(p,out/'sources'/p.name)
    with (out/'searches.jsonl').open('x') as handle:
        for source,lists,seed,frame in cases:
            model,ch,constraints,truth,_,y_hash=load_query(ROOT/source,ROOT/lists,seed,frame)
            root=root_cell(model.keys,model.b,constraints)
            for width in (4,8):
                result=search(model.code,ch,model.keys,constraints,beam_width=width,observer_pair=truth)
                tick=time.perf_counter(); pairs,logs,mix=component_mix(model.code,ch,result['pairs'],result['log_weights'])
                mix.update(seconds=time.perf_counter()-tick,true_pair_rank=pairs.index(truth)+1 if truth in pairs else None,
                           pairs=pairs[:32],log_weights=logs[:32])
                result.update(seed=seed,frame=frame,y_sha256=y_hash,actual_pair=truth,mix=mix)
                handle.write(json.dumps(json_safe(result),allow_nan=False)+'\n');handle.flush()
                print('search',seed,width,'queries',result['queries'],'depth',result['depth'],'true pair',result['true_pair_rank'],
                      'mixed',mix['true_pair_rank'],'first discovery',result['first_discovery'],'seconds',result['seconds'],flush=True)
            tick=time.perf_counter(); pairs,metrics,meta=cell_scl(model.code,ch,root,32768,True,truth)
            result=dict(seed=seed,frame=frame,control='projected_root32768',pairs=pairs,log_weights=(-metrics).tolist(),meta=meta,
                        y_sha256=y_hash,actual_pair=truth,true_pair_rank=pairs.index(truth)+1 if truth in pairs else None,
                        total_seconds=time.perf_counter()-tick)
            handle.write(json.dumps(json_safe(result),allow_nan=False)+'\n');handle.flush()
            print('control',seed,'true pair',result['true_pair_rank'],'seconds',result['total_seconds'],flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=6))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    panel(parser.parse_args().out)
