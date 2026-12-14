"""Affine-compatible reliability-basis queries with full Hamming balls and explicit omitted-mass bounds."""

import argparse
from collections import defaultdict
import hashlib
import itertools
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
from framework.polar_tractable import ParityReference, bits, independent, integer
from diagnose_cell_beam import Cell
from diagnose_cell_joint_constraints import json_safe
from diagnose_joint_prefix import payload_from_path


def affine_cell(keys,b,equations):
    cell=Cell((0,),tuple(keys),np.ones(len(keys)),(1<<b)-1)
    for original,rhs in equations:
        if not 0<=original<1<<b or rhs not in (0,1):raise ValueError('Invalid affine equation')
        reduced=original
        for key,value in cell.path:
            if reduced&(1<<(key.bit_length()-1)):reduced,rhs=reduced^key,rhs^value
        if reduced:cell=cell.split(reduced)[0][rhs]
        elif rhs:raise ValueError('Empty affine cell')
    return cell


def ball_tail_log(coefficients,radius):
    """Exact independent-basis probability outside a Hamming ball, without subtracting from one."""
    mass=np.full(radius+1,-np.inf);mass[0]=0.;tail=-math.inf
    for value in coefficients:
        error=-float(np.logaddexp(0.,2*abs(value)));correct=-float(np.logaddexp(0.,-2*abs(value)))
        tail=float(np.logaddexp(tail,mass[-1]+error))
        mass=np.logaddexp(mass+correct,np.r_[-np.inf,mass[:-1]+error])
    return tail


def query(code,log_factors,equations=(),*,radius=2,candidate_cap=4096,observer_word=None):
    started=time.perf_counter();factors=np.asarray(log_factors,dtype=float)
    if factors.shape!=(code.n,2) or not np.isfinite(factors).all():raise ValueError('Require finite original binary factors')
    if not isinstance(radius,int) or radius<0 or candidate_cap<1:raise ValueError('Invalid full-ball budget')
    keys=[integer(row) for row in code.encode(np.eye(code.payload_bits,dtype=np.uint8)).T]
    cell=affine_cell(keys,code.payload_bits,equations)
    free=[j for j in range(code.payload_bits) if cell.free>>j&1];rank=len(free)
    count=sum(math.comb(rank,j) for j in range(min(radius,rank)+1))
    if count>candidate_cap:raise ValueError('Declared cap cannot cover the complete Hamming ball')
    coefficients=defaultdict(float);constant=float(factors.mean(1).sum())
    field=(factors[:,0]-factors[:,1])/2
    for key,phase,value in zip(cell.keys,cell.signs,field):
        reduced=sum(((key>>position)&1)<<j for j,position in enumerate(free))
        coefficients[reduced]+=float(phase*value)
    constant+=coefficients.pop(0,0.)
    chosen=[];pivots={}
    for key in sorted(coefficients,key=lambda key:(-abs(coefficients[key]),key)):
        if independent(key,pivots):chosen.append(key)
    if len(chosen)!=rank:raise ValueError('This query requires an injective restricted encoder')
    inverse=ParityReference._inverse(chosen);weights=np.array([coefficients[key] for key in chosen])
    center=sum(int(value<0)<<j for j,value in enumerate(weights))
    remainder=sum(abs(value) for key,value in coefficients.items() if key not in set(chosen))
    basis_seconds=time.perf_counter()-started;words=[];coordinates=[]
    for order in range(min(radius,rank)+1):
        for changed in itertools.combinations(range(rank),order):
            coordinate=center
            for j in changed:coordinate^=1<<j
            reduced=sum(((row&coordinate).bit_count()%2)<<j for j,row in enumerate(inverse))
            path=cell.path+tuple((1<<position,(reduced>>j)&1) for j,position in enumerate(free))
            words.append(payload_from_path(path));coordinates.append(coordinate)
    coded=code.encode(np.array([bits(word,code.payload_bits) for word in words]))
    values=factors[np.arange(code.n)[None],coded].sum(1)
    order=sorted(range(len(words)),key=lambda j:(-values[j],words[j]))
    words=[words[j] for j in order];values=values[order]
    lower=float(logsumexp(values));tail=ball_tail_log(weights,min(radius,rank))
    envelope=constant+remainder+float(np.logaddexp(weights,-weights).sum())
    upper=float(np.logaddexp(lower,envelope+tail))
    meta=dict(free_bits=rank,cell_path=cell.path,radius=radius,candidate_cap=candidate_cap,candidates=count,
        selected_rows=chosen,free_positions=free,basis_weights=weights.tolist(),center=center,
        log_mass_lower=lower,log_mass_upper=upper,log_mean_lower=lower-rank*math.log(2),
        log_mean_upper=upper-rank*math.log(2),log_proposal_tail=tail,remainder_bound=remainder,
        basis_seconds=basis_seconds,seconds=time.perf_counter()-started,complete=radius>=rank,
        work=dict(generator_entries=code.payload_bits*code.n,encoded_words=count,physical_symbol_scores=count*code.n,
                  basis_rows_tested=len(coefficients),proposal_tail_steps=rank*(min(radius,rank)+1)))
    if observer_word is not None:
        if any((observer_word&key).bit_count()%2!=rhs for key,rhs in equations):raise ValueError('Observer outside cell')
        reduced=sum(((observer_word>>position)&1)<<j for j,position in enumerate(free))
        coordinate=sum(((key&reduced).bit_count()%2)<<j for j,key in enumerate(chosen))
        distance=(coordinate^center).bit_count()
        meta.update(observer_flip_distance=distance,observer_rank=words.index(observer_word)+1 if observer_word in words else None)
        if (observer_word in words)!=(distance<=radius):raise AssertionError('Full-ball inclusion disagrees with basis distance')
    return words,values,meta


def conditional_factors(code,channels,companion,fixed_role):
    if fixed_role not in (0,1):raise ValueError('Require one of two fixed roles')
    coded=code.encode(bits(companion,code.payload_bits))
    first,second=(2*coded,2*coded+1) if fixed_role==0 else (coded,2+coded)
    return channels[np.arange(code.n)[:,None],np.column_stack((first,second))]


def panel(source,reference,out):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    paths=[Path(__file__),ROOT/'tests/polar_cell_affine_basis_test.py',ROOT/'framework/polar_tractable.py',
           Path(__file__).with_name('diagnose_cell_beam.py'),Path(__file__).with_name('diagnose_joint_prefix.py')]
    design=dict(scope='Six true-companion conditional diagnostics from all three fresh AT pair contexts; oracle only.',
        source=str(source),reference=str(reference),radii=[0,1,2],candidate_cap=4096,
        selection='Every stored context, both fixed roles, every declared complete radius; no truth in basis selection.',
        source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (source/'contexts.json',reference/'diagnostics.json')})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for path in paths:shutil.copy2(path,out/'sources'/path.name)
    controls={row['seed']:row for row in json.loads((reference/'diagnostics.json').read_text())}
    records=0
    with (out/'queries.jsonl').open('x') as handle:
        for context in json.loads((source/'contexts.json').read_text()):
            code=PolarCode(context['payload_bits'],context['code_length'],context['crc_bits'])
            inputs=source/context['input_file']
            if hashlib.sha256(inputs.read_bytes()).hexdigest()!=context['input_sha256']:raise ValueError('Changed channel input')
            with np.load(inputs) as data:channels=data['channels']
            for fixed_role in (0,1):
                actual=context['actual_pair'];factors=conditional_factors(code,channels,actual[fixed_role],fixed_role)
                equations=tuple(tuple(row) for row in context['constraints'][1-fixed_role])
                reference_query=controls[context['seed']]['oracle_true_companion'][fixed_role]
                for radius in (0,1,2):
                    words,values,meta=query(code,factors,equations,radius=radius,candidate_cap=4096,
                                            observer_word=actual[1-fixed_role])
                    row=dict(seed=context['seed'],frame=context['frame'],fixed_role=fixed_role,
                        actual_pair=actual,oracle_companion=True,input_sha256=context['input_sha256'],
                        words=words,log_weights=values.tolist(),meta=meta,
                        scl128_true_pair_rank=reference_query['true_pair_rank'],
                        scl128_seconds=reference_query['meta']['total_query_seconds'])
                    handle.write(json.dumps(json_safe(row),allow_nan=False)+'\n');handle.flush();records+=1
                    print(context['seed'],context['frame'],'fixed',fixed_role,'radius',radius,'free',meta['free_bits'],
                          'distance',meta['observer_flip_distance'],'rank',meta['observer_rank'],
                          'seconds',meta['seconds'],flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=records))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();panel(args.source,args.reference,args.out)
