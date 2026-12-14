"""Low-cost conditional-companion control, declared separately from the fresh group-search panel."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import integer
from diagnose_cell_joint_constraints import json_safe
from diagnose_cell_joint_search import conditional_candidates
from diagnose_cell_relational import load_query, root_cell
from replicate_cell_joint_search import evaluate_pool


def panel(source,out,declare_only=False):
    if declare_only:
        out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
        files=[Path(__file__),*(Path(__file__).with_name(name) for name in ('diagnose_cell_joint_search.py',
            'diagnose_cell_joint_constraints.py','replicate_cell_joint_search.py')),
            ROOT/'tests/polar_cell_joint_constraints_test.py']
        design=dict(scope='Supplementary cheap control motivated by the two earlier root-list component ranks.',
            fresh_context_source=str(source),all_fresh_contexts=True,root_list=128,conditional_list=128,
            companions_per_role=8,rounds=1,final_companion_mix=8,no_truth_in_candidates=True,
            old_cases=[['results/polar_cell_beam_2026-11-05_density_large','results/polar_cell_likelihood_2026-11-05_pair_large',4501,0],
                       ['results/polar_cell_pair_replication_2026-11-05/query_source','results/polar_cell_pair_replication_2026-11-05/joint',4502,1]],
            inputs_sha256={str(source/name):hashlib.sha256((source/name).read_bytes()).hexdigest()
                           for name in ('design.json','contexts.json')},
            source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
        for p in files:shutil.copy2(p,out/'sources'/p.name)
        return
    design=json.loads((out/'design.json').read_text())
    for p,expected in design['source_sha256'].items():
        if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=expected:raise ValueError('Declared control source changed')
    for p,expected in design['inputs_sha256'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=expected:raise ValueError('Declared control input changed')
    cases=[]
    for original,lists,seed,frame in design['old_cases']:
        model,ch,constraints,truth,_,y_hash=load_query(ROOT/original,ROOT/lists,seed,frame)
        cases.append((model.code,model.keys,ch,constraints,truth,dict(seed=seed,frame=frame,group='earlier_selected',y_sha256=y_hash)))
    for context in json.loads((source/'contexts.json').read_text()):
        code=PolarCode(context['payload_bits'],context['code_length'],context['crc_bits'])
        generator=code.encode(np.eye(code.payload_bits,dtype=np.uint8))
        if hashlib.sha256(generator.tobytes()).hexdigest()!=context['generator_sha256']:raise ValueError('Code changed')
        with np.load(source/context['input_file']) as data:ch=data['channels']
        constraints=tuple(tuple(tuple(row) for row in path) for path in context['constraints'])
        cases.append((code,[integer(row) for row in generator.T],ch,constraints,context['actual_pair'],
                      dict(seed=context['seed'],frame=context['frame'],group='fresh',y_sha256=context['y_sha256'])))
    with (out/'queries.jsonl').open('x') as handle:
        for code,keys,ch,constraints,truth,labels in cases:
            root=root_cell(keys,code.payload_bits,constraints)
            result=conditional_candidates(code,ch,keys,constraints,list_width=128,seeds=8)
            evaluated,_=evaluate_pool(code,ch,root,result['pairs'],result['log_weights'],truth)
            row=dict(**labels,result=result,association=evaluated,
                     total_receiver_seconds=result['seconds']+evaluated['association_seconds'])
            handle.write(json.dumps(json_safe(row),allow_nan=False)+'\n');handle.flush()
            print(labels,'queries',result['queries'],'before',evaluated['before']['true_pair_rank'],
                  'after',evaluated['after']['true_pair_rank'],'seconds',row['total_receiver_seconds'],flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=len(cases)))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--declare-only',action='store_true')
    args=parser.parse_args();panel(args.source,args.out,args.declare_only)
