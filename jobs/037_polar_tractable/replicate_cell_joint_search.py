"""Prospective fixed-budget projection, group-search and association comparison on fresh first-loss cuts."""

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
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_beam import run
from diagnose_cell_joint_constraints import cell_scl, json_safe
from diagnose_cell_joint_search import companion_mix, search
from diagnose_cell_likelihood import frozen_cut
from diagnose_cell_relational import root_cell
from rollback_frames import geometry, make_frame


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(out, cases):
    contexts=[]; prepared=[]
    for seed in sorted({seed for seed,_ in cases}):
        model,balance=geometry(seed)
        for _,frame in (case for case in cases if case[0]==seed):
            scenario,truth=make_frame(model,seed,frame); audit=[]; observer_seconds=[0.]

            def observe(step,cells,states,trace):
                if audit and not audit[-1]['compatible_states']:return
                started=time.perf_counter(); occupied=Counter(); outside=0
                for word in truth:
                    found=[i for i,cell in cells.items() if cell.contains(model,word)]
                    if len(found)>1:raise AssertionError('Source partition overlap')
                    if found:occupied[found[0]]+=1
                    else:outside+=1
                compatible=sum(not outside and state.counts==occupied for state in states)
                audit.append(dict(step=step,compatible_states=compatible,outside_copies=outside,
                                  split_kind=trace.get('split_kind','initial')))
                observer_seconds[0]+=time.perf_counter()-started

            _,meta=run(scenario,width=32,max_refinements=256,priority='density',pattern_split='isolate',observer=observe)
            loss=next((row for row in audit if not row['compatible_states']),None)
            record=dict(seed=seed,frame=frame,snr=.5,split='isolate',oracle=False,first_truth_loss=loss,audit=audit,
                y_sha256=digest(scenario.y.tobytes()),geometry_sha256=digest(model.positions.tobytes()+model.amplitudes.tobytes()),
                observer_seconds=observer_seconds[0],balance=balance,**meta)
            if loss is None:
                record['eligibility']='no_first_loss_within_cap'
            elif loss['split_kind']!='payload':
                record['eligibility']='non_payload_first_loss'
            else:
                started=time.perf_counter(); cells,states,focus,trace,_=frozen_cut(scenario,record)
                truth_counts=Counter()
                for word in truth:
                    found=[i for i,cell in cells.items() if cell.contains(model,word)]
                    if len(found)!=1:raise AssertionError('First-loss frontier does not cover truth uniquely')
                    truth_counts[found[0]]+=1
                compatible=[i for i,state in enumerate(states) if state.counts==truth_counts]
                if len(compatible)!=1:raise AssertionError('Expected exactly one compatible child before pruning')
                true_index=compatible[0]; state=states[true_index]
                chosen=[i for i in focus for _ in range(state.counts.get(i,0))]
                record.update(focus_copies=len(chosen),true_child_index=true_index,
                              true_child_gaussian_rank=1+sum(s.score>state.score+1e-9 for s in states))
                record['eligibility']='pair_context' if len(chosen)==2 else 'other_focus_occupancy'
                if len(chosen)==2:
                    selected=[cells[i] for i in chosen]; p=selected[0].patterns[0]
                    if any(cell.patterns!=(p,) for cell in selected):raise AssertionError('Mixed patterns in local pair')
                    residual,variance=scenario.y-state.mean,state.variance.copy()
                    for cell in selected:
                        indices,mean,var=cell.moments(model); residual[indices]+=mean; variance[indices]-=var
                    if np.min(variance)<scenario.noise_var*(1-1e-9):raise AssertionError('Invalid outside variance')
                    variance=np.maximum(variance,scenario.noise_var)
                    a,r,d=model.amplitudes[p],residual[model.positions[p]],variance[model.positions[p]]
                    sums=np.array([2.,0.,0.,-2.])
                    channels=(a[:,None]*r[:,None]*sums-.5*a[:,None]**2*sums**2)/d[:,None]
                    channels-=logsumexp(channels,axis=1,keepdims=True)
                    remaining=sorted(truth); actual=[]
                    for cell in selected:
                        word=next(word for word in remaining if cell.contains(model,word))
                        actual.append(model.split(word)[1]);remaining.remove(word)
                    inputs=out/'inputs'/f'{seed}_{frame}.npz'
                    np.savez(inputs,channels=channels,amplitudes=a,residual=r,variance=d,positions=model.positions[p])
                    generator=model.code.encode(np.eye(model.b,dtype=np.uint8))
                    context=dict(seed=seed,frame=frame,pattern=p,cells=chosen,constraints=[cell.path for cell in selected],
                        actual_pair=actual,B=100,payload_bits=model.b,code_length=model.code.n,crc_bits=16,
                        generator_sha256=digest(generator.tobytes()),input_file=str(inputs.relative_to(out)),
                        input_sha256=digest(inputs.read_bytes()),y_sha256=record['y_sha256'],
                        geometry_sha256=record['geometry_sha256'],whole_pair_context_supplied=True)
                    contexts.append(context)
                record['cut_extraction_seconds']=time.perf_counter()-started
            prepared.append(record)
            with (out/'frames.jsonl').open('a') as handle:handle.write(json.dumps(json_safe(record),allow_nan=False)+'\n')
            print('frame',seed,frame,record['eligibility'],loss,'focus',record.get('focus_copies'),flush=True)
    (out/'contexts.json').write_text(json.dumps(contexts,indent=2)+'\n')
    return prepared,contexts


def physical_scores(code,channels,pairs):
    values=[]
    for start in range(0,len(pairs),512):
        encoded=code.encode(np.array([[bits(a,code.payload_bits),bits(b,code.payload_bits)] for a,b in pairs[start:start+512]]))
        values.extend(channels[np.arange(code.n)[None],(encoded[:,0]<<1)|encoded[:,1]].sum(1).tolist())
    return np.array(values)


def evaluate_pool(code,channels,root,pairs,logs,truth):
    started=time.perf_counter(); supplied=[tuple(pair) for pair in pairs]
    options={tuple(truth),tuple(reversed(truth))}
    options={pair for pair in options if root.contains((pair[0]<<code.payload_bits)|pair[1])}
    def rank(values):return next((i+1 for i,pair in enumerate(values) if tuple(pair) in options),None)
    components=[{},{}]
    for pair,value in zip(supplied,logs):
        if not root.contains((pair[0]<<code.payload_bits)|pair[1]):raise AssertionError('Generated pair outside root')
        for j,word in enumerate(pair):components[j][word]=max(components[j].get(word,-math.inf),value)
    orders=[sorted(group,key=lambda w:(-group[w],w)) for group in components]
    component_ranks=[[orders[j].index(pair[j])+1 if pair[j] in components[j] else None for j in (0,1)]
                     for pair in sorted(options)]
    actual=physical_scores(code,channels,supplied)
    error=float(np.max(np.abs(actual-np.asarray(logs)))) if supplied else 0.
    if error>1e-8:raise AssertionError('Original polar pool score changed')
    before=dict(true_pair_rank=rank(supplied),component_ranks=component_ranks,component_counts=list(map(len,components)))
    mix_started=time.perf_counter(); mixed,mixed_logs,work=companion_mix(code,channels,supplied,logs,seeds=8)
    mix_seconds=time.perf_counter()-mix_started
    mixed_error=float(np.max(np.abs(physical_scores(code,channels,mixed[:32])-mixed_logs[:32]))) if mixed else 0.
    if mixed_error>1e-8:raise AssertionError('Returned companion scores changed')
    if any(not root.contains((a<<code.payload_bits)|b) for a,b in mixed):raise AssertionError('Association left root')
    mixed_rank=rank(mixed)
    if mixed_rank is not None:
        expected=physical_scores(code,channels,[mixed[mixed_rank-1]])[0]
        if abs(expected-mixed_logs[mixed_rank-1])>1e-8:raise AssertionError('Recovered pair score changed')
    result=dict(before=before,after=dict(true_pair_rank=mixed_rank,pairs=mixed[:32],log_weights=mixed_logs[:32],
        log_mean_lower=float(logsumexp(mixed_logs))-root.free.bit_count()*math.log(2)),work=work,
        association_seconds=mix_seconds,audit_seconds=time.perf_counter()-started-mix_seconds,
        original_physical_scores_checked=len(supplied),maximum_score_error=max(error,mixed_error))
    return result,options


def symmetric_retention(result,options,b):
    history=[]
    for depth in range(1,result['depth']+1):
        rows=[r for r in result['records'] if r['depth']==depth]
        rows.sort(key=lambda r:(-r['meta']['log_mass_lower'],r['path']))
        ranks=[i+1 for i,row in enumerate(rows) if any(all((((a<<b)|c)&q).bit_count()%2==rhs
               for q,rhs in row['path']) for a,c in options)]
        history.append(dict(depth=depth,first_compatible_rank=min(ranks) if ranks else None,
                            retained=bool(ranks and min(ranks)<=result['beam_width'])))
    return dict(first_loss=next((row for row in history if not row['retained']),None),trace=history)


def panel(out):
    out.mkdir(parents=True,exist_ok=False);(out/'inputs').mkdir();(out/'sources').mkdir()
    cases=[(seed,frame) for seed in range(4510,4516) for frame in (0,1)]
    paths=[Path(__file__),ROOT/'tests/polar_cell_joint_constraints_test.py',ROOT/'baselines/polar.py',
           *(Path(__file__).with_name(name) for name in ('diagnose_cell_joint_search.py','diagnose_cell_joint_constraints.py',
             'diagnose_cell_relational.py','diagnose_cell_likelihood.py','diagnose_cell_beam.py','rollback_frames.py'))]
    design=dict(scope='Fresh fixed frames; all first-loss outcomes reported; only two-copy focus contexts queried.',
        cases=cases,source_beam=32,source_cap=256,B=100,K=100,EbN0=.5,
        group_beam=4,group_list=128,group_queries=255,group_projection=[False,True],
        projected_root_widths=[32768,65536],companion_seeds=8,
        success='Either legal ordering of the actual two-copy multiset; components must be generated, never supplied.',
        stopping='Every declared eligible context gets every arm regardless of success; no extra frames after observing results.',
        source_sha256={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in paths})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for path in paths:shutil.copy2(path,out/'sources'/path.name)
    prepared,contexts=prepare(out,cases);records=0
    with (out/'queries.jsonl').open('x') as handle:
        for context in contexts:
            code=PolarCode(context['payload_bits'],context['code_length'],context['crc_bits'])
            generator=code.encode(np.eye(code.payload_bits,dtype=np.uint8))
            if digest(generator.tobytes())!=context['generator_sha256']:raise AssertionError('Code changed')
            keys=[integer(row) for row in generator.T]
            with np.load(out/context['input_file']) as data:channels=data['channels']
            constraints=tuple(tuple(tuple(row) for row in path) for path in context['constraints'])
            root=root_cell(keys,code.payload_bits,constraints)
            for arm in ('causal_group','projected_group','root32768','root65536'):
                if arm.endswith('group'):
                    result=search(code,channels,keys,constraints,beam_width=4,list_width=128,query_cap=255,
                                  projected=arm=='projected_group')
                    pairs,logs=result['pairs'],result['log_weights']; seconds=result['seconds']
                else:
                    started=time.perf_counter()
                    pairs,metrics,meta=cell_scl(code,channels,root,int(arm[4:]),True)
                    seconds=time.perf_counter()-started;logs=(-metrics).tolist()
                    result=dict(pairs=pairs,log_weights=logs,meta=meta,seconds=seconds)
                association,options=evaluate_pool(code,channels,root,pairs,logs,context['actual_pair'])
                if arm.endswith('group'):result['multiset_retention']=symmetric_retention(result,options,code.payload_bits)
                row=dict(seed=context['seed'],frame=context['frame'],arm=arm,context=context,result=result,
                         association=association,total_receiver_seconds=seconds+association['association_seconds'])
                handle.write(json.dumps(json_safe(row),allow_nan=False)+'\n');handle.flush();records+=1
                print('query',context['seed'],context['frame'],arm,'before',association['before']['true_pair_rank'],
                      'after',association['after']['true_pair_rank'],'seconds',row['total_receiver_seconds'],flush=True)
    summary=dict(status='finished',frames=len(prepared),eligible_contexts=len(contexts),records=records,
                 eligibility=dict(Counter(record['eligibility'] for record in prepared)))
    (out/'complete.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    panel(parser.parse_args().out)
