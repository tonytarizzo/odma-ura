"""Fixed whole-code BP control on saved actual-companion conditional queries; oracle contexts only."""

import argparse
import hashlib
import json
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
from diagnose_cell_affine_basis import conditional_factors
from diagnose_cell_bp import guided_words, polar_graph
from diagnose_cell_likelihood import affine_scl
from diagnose_cell_joint_constraints import cell_scl
from diagnose_cell_relational import root_cell
from diagnose_cell_graph_quotient import quotient_graph, quotient_guided_words


def projected_affine_scl(code,llr,constraints=(),width=128):
    """Use the checked exact-support kernel with a fixed zero auxiliary codeword."""
    binary=np.column_stack((-np.logaddexp(0.,-llr),-np.logaddexp(0.,llr)))
    channels=np.repeat(binary,2,axis=1)
    generator=code.encode(np.eye(code.payload_bits,dtype=np.uint8))
    keys=[integer(row) for row in generator.T]
    root=root_cell(keys,code.payload_bits,(constraints,tuple((1<<j,0) for j in range(code.payload_bits))))
    pairs,metrics,meta=cell_scl(code,channels,root,width,projected=True)
    constant=code.n*np.log(2)
    meta['log_mass_lower']+=constant;meta['log_mass_upper']+=constant
    payloads=np.array([bits(first,code.payload_bits) for first,second in pairs],dtype=np.uint8).reshape(-1,code.payload_bits)
    if any(second for first,second in pairs):raise AssertionError('Auxiliary word was not fixed')
    return payloads,metrics-constant,meta


def physical_pool(code,factors,payloads):
    words=sorted(set(map(integer,payloads)))
    if not words:return dict(words=[],log_weights=[])
    encoded=code.encode(np.array([bits(word,code.payload_bits) for word in words]))
    scores=factors[np.arange(code.n)[None],encoded].sum(1)
    order=sorted(range(len(words)),key=lambda j:(-scores[j],words[j]))
    return dict(words=[words[j] for j in order],log_weights=[float(scores[j]) for j in order])


def query(code,factors,constraints,iterations=50,checkpoints=(5,20,50),width=128,wide=512,projected=False,contracted=False):
    started=time.perf_counter();factors=np.asarray(factors,dtype=float)
    if factors.shape!=(code.n,2) or not np.isfinite(factors).all():raise ValueError('Finite original binary factors required')
    llr=factors[:,0]-factors[:,1];constant=float(np.logaddexp(factors[:,0],factors[:,1]).sum())
    provider=projected_affine_scl if projected else affine_scl
    pools={};work={};times={};base_payloads=None;base_meta=None
    for name,size in (('scl128',width),('scl512',wide)):
        tick=time.perf_counter();payloads,_,meta=provider(code,llr,constraints,size)
        pools[name]=physical_pool(code,factors,payloads);times[name]=time.perf_counter()-tick;work[name]=meta['work']
        if name=='scl128':base_payloads=payloads;base_meta=meta
    tick=time.perf_counter()
    graph_data=quotient_graph(code,constraints) if contracted else polar_graph(code,constraints)
    graph=graph_data['graph'] if contracted else graph_data[0]
    guide_provider=quotient_guided_words if contracted else guided_words
    times['graph_setup']=time.perf_counter()-tick
    tick=time.perf_counter()
    guided,guide_meta=guide_provider(code,llr,constraints,graph_data,width=width,iterations=iterations,
                                  checkpoints=checkpoints,list_provider=provider)
    pools['bp_only']=physical_pool(code,factors,guided)
    union=np.concatenate((base_payloads,guided),axis=0)
    pools['bp_union']=physical_pool(code,factors,union);times['bp_and_rescore']=time.perf_counter()-tick
    lower=float(logsumexp(pools['bp_union']['log_weights']))
    upper=constant+base_meta['log_mass_upper']
    if lower>upper+1e-8:raise AssertionError('Union exceeds valid original-channel mass bound')
    return dict(pools=pools,guide=guide_meta,work=work,times=times,seconds=time.perf_counter()-started,
        graph_variables=graph.variables,graph_edges=graph.edges,projected=projected,contracted=contracted,
        free_bits=base_meta['free_bits'],log_mass_lower=lower,log_mass_upper=upper,
        log_mean_lower=lower-base_meta['free_bits']*np.log(2),
        log_mean_upper=upper-base_meta['free_bits']*np.log(2),
        receiver_seconds=times['scl128']+times['graph_setup']+times['bp_and_rescore'])


def panel(source,out,projected=False,contracted=False):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    paths=[Path(__file__),ROOT/'tests/polar_cell_conditional_bp_test.py',ROOT/'baselines/polar.py',
        *(Path(__file__).with_name(name) for name in ('diagnose_cell_bp.py','diagnose_cell_affine_basis.py',
            'diagnose_cell_likelihood.py','diagnose_joint_prefix.py','diagnose_cell_joint_constraints.py',
            'diagnose_cell_relational.py','diagnose_cell_graph_quotient.py'))]
    if contracted:paths.append(ROOT/'tests/polar_cell_graph_quotient_test.py')
    design=dict(scope='All six AT true-companion conditional contexts; oracle companion and containing cell.',
        iterations=50,checkpoints=[5,20,50],damping=.5,message_cap=30,graph='native',list_width=128,
        plain_control_width=512,projected=projected,contracted=contracted,
        stopping='Run every context and both fixed roles; no post-result tuning.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        input_sha256={str(source/'contexts.json'):hashlib.sha256((source/'contexts.json').read_bytes()).hexdigest()})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for p in paths:shutil.copy2(p,out/'sources'/p.name)
    records=0
    with (out/'queries.jsonl').open('x') as handle:
        for context in json.loads((source/'contexts.json').read_text()):
            code=PolarCode(context['payload_bits'],context['code_length'],context['crc_bits'])
            generator=code.encode(np.eye(code.payload_bits,dtype=np.uint8))
            if hashlib.sha256(generator.tobytes()).hexdigest()!=context['generator_sha256']:raise ValueError('Changed code')
            channel_path=source/context['input_file']
            if hashlib.sha256(channel_path.read_bytes()).hexdigest()!=context['input_sha256']:raise ValueError('Changed channel')
            with np.load(channel_path) as data:channels=data['channels']
            for role in (0,1):
                actual=context['actual_pair'];factors=conditional_factors(code,channels,actual[role],role)
                equations=tuple(tuple(x) for x in context['constraints'][1-role])
                result=query(code,factors,equations,projected=projected,contracted=contracted)
                ranks={name:pool['words'].index(actual[1-role])+1 if actual[1-role] in pool['words'] else None
                       for name,pool in result['pools'].items()}
                row=dict(seed=context['seed'],frame=context['frame'],fixed_role=role,oracle_companion=True,
                         result=result,true_ranks=ranks)
                handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();records+=1
                print(row['seed'],role,ranks,'seconds',result['receiver_seconds'],flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=records))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--projected',action='store_true')
    parser.add_argument('--contracted',action='store_true')
    args=parser.parse_args();panel(args.source,args.out,args.projected,args.contracted)
