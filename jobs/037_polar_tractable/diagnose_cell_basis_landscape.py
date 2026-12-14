"""Exact physical one/two-basis-flip controls and oracle error-subcube diagnostics."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import ParityReference, bits
from diagnose_cell_affine_basis import conditional_factors
from diagnose_joint_prefix import payload_from_path


class Landscape:
    def __init__(self,code,factors,meta):
        self.code=code;self.factors=np.asarray(factors);self.meta=meta;self.rank=meta['free_bits']
        self.inverse=ParityReference._inverse(meta['selected_rows'])
        self.origin=self.word(0)
        self.directions=[self.word(1<<j)^self.origin for j in range(self.rank)]
        encoded=code.encode(np.array([bits(word,code.payload_bits) for word in [self.origin]+self.directions]))
        self.effects=encoded[1:].T.astype(bool)
        self.coefficients=(self.factors[:,0]-self.factors[:,1])/2*(1.-2.*encoded[0])
        self.constant=float(self.factors.mean(1).sum())

    def word(self,coordinate):
        reduced=sum(((row&coordinate).bit_count()%2)<<j for j,row in enumerate(self.inverse))
        path=tuple(tuple(row) for row in self.meta['cell_path'])
        path+=tuple((1<<position,(reduced>>j)&1) for j,position in enumerate(self.meta['free_positions']))
        return payload_from_path(path)

    def coordinate(self,word):
        if any((word&row).bit_count()%2!=rhs for row,rhs in self.meta['cell_path']):
            raise ValueError('Word outside supplied affine cell')
        reduced=sum(((word>>position)&1)<<j for j,position in enumerate(self.meta['free_positions']))
        return sum(((row&reduced).bit_count()%2)<<j for j,row in enumerate(self.meta['selected_rows']))

    def terms(self,coordinate):
        chosen=[j for j in range(self.rank) if coordinate>>j&1]
        parity=np.sum(self.effects[:,chosen],axis=1)%2
        return self.coefficients*(1.-2.*parity)

    def physical(self,coordinates):
        words=[self.word(value) for value in coordinates]
        encoded=self.code.encode(np.array([bits(word,self.code.payload_bits) for word in words]))
        return words,self.factors[np.arange(self.code.n)[None],encoded].sum(1)

    def moves(self,order):
        if order not in (1,2):raise ValueError('Only declared one/two-coordinate moves supported')
        masks=[];columns=[]
        for size in range(1,order+1):
            for nodes in itertools.combinations(range(self.rank),size):
                masks.append(sum(1<<j for j in nodes))
                columns.append(np.logical_xor.reduce(self.effects[:,nodes],axis=1))
        matrix=np.column_stack(columns).astype(float) if columns else np.empty((self.code.n,0))
        return masks,matrix

    def ascent(self,start,order=2,max_steps=32,keep=128):
        if max_steps<1 or keep<1:raise ValueError('Positive step/list caps required')
        tick=time.perf_counter();masks,matrix=self.moves(order);build_seconds=time.perf_counter()-tick
        coordinate=self.coordinate(start);seen={};path=[];terminated=False;maximum_gain=None
        for step in range(max_steps+1):
            terms=self.terms(coordinate);value=self.constant+float(terms.sum());seen[coordinate]=value
            path.append(dict(coordinate=coordinate,word=self.word(coordinate),log_weight=value))
            gains=-2.*(terms@matrix)
            for mask,gain in zip(masks,gains):seen[coordinate^mask]=value+float(gain)
            if not len(gains):maximum_gain=None;terminated=True;break
            best=int(np.argmax(gains));maximum_gain=float(gains[best])
            if maximum_gain<=1e-9:terminated=True;break
            if step==max_steps:break
            coordinate^=masks[best]
        selected=sorted(seen,key=lambda value:(-seen[value],value))[:keep]
        words,physical=self.physical(selected)
        error=max((abs(seen[value]-score) for value,score in zip(selected,physical)),default=0.)
        if error>1e-8:raise AssertionError('Character move score disagrees with physical encoding')
        return dict(words=words,log_weights=physical.tolist(),path=path,terminated_local=terminated,
            final_maximum_gain=maximum_gain,order=order,steps=len(path)-1,evaluated_unique=len(seen),
            move_evaluations=len(path)*len(masks),symbol_gain_terms=len(path)*matrix.size,
            matrix_bytes=matrix.nbytes,build_seconds=build_seconds,seconds=time.perf_counter()-tick,
            max_physical_error=error)

    def beam(self,starts,width=8,rounds=8,keep=128):
        if min(width,rounds,keep)<1:raise ValueError('Positive beam budgets required')
        tick=time.perf_counter();masks,matrix=self.moves(2)
        frontier=list(dict.fromkeys(self.coordinate(word) for word in starts))
        if len(frontier)>width:raise ValueError('Initial states exceed beam width')
        seen={value:self.constant+float(self.terms(value).sum()) for value in frontier}
        expanded=set();trace=[]
        for step in range(rounds):
            candidates={}
            for coordinate in frontier:
                expanded.add(coordinate);terms=self.terms(coordinate)
                value=self.constant+float(terms.sum());gains=-2.*(terms@matrix)
                for mask,gain in zip(masks,gains):
                    child=coordinate^mask;score=value+float(gain);seen[child]=score
                    if child not in expanded:candidates[child]=score
            candidates={value:score for value,score in candidates.items() if value not in expanded}
            trace.append(dict(round=step,expanded=list(frontier),children=len(candidates)))
            frontier=sorted(candidates,key=lambda value:(-candidates[value],value))[:width]
            if not frontier:break
        selected=sorted(seen,key=lambda value:(-seen[value],value))[:keep]
        words,physical=self.physical(selected)
        error=max((abs(seen[value]-score) for value,score in zip(selected,physical)),default=0.)
        if error>1e-8:raise AssertionError('Beam gains disagree with physical encoding')
        return dict(words=words,log_weights=physical.tolist(),trace=trace,width=width,rounds=rounds,
            expansions=len(expanded),evaluated_unique=len(seen),move_evaluations=len(expanded)*len(masks),
            symbol_gain_terms=len(expanded)*matrix.size,matrix_bytes=matrix.nbytes,
            max_physical_error=error,seconds=time.perf_counter()-tick)


def error_cube(landscape,center,actual,max_dimension=12):
    tick=time.perf_counter();target=landscape.coordinate(actual);errors=center^target
    indices=[j for j in range(landscape.rank) if errors>>j&1]
    if len(indices)>max_dimension:raise ValueError('Oracle cube exceeds declared diagnostic cap')
    coordinates=[center^sum(((mask>>j)&1)<<position for j,position in enumerate(indices))
                 for mask in range(1<<len(indices))]
    words,values=landscape.physical(coordinates);out=[]
    for order in (1,2):
        reachable=[False]*len(words);reachable[0]=True
        best_floor=np.full(len(words),-np.inf);best_floor[0]=values[0]
        for mask in range(1,len(words)):
            selected=[j for j in range(len(indices)) if mask>>j&1]
            for size in range(1,order+1):
                for nodes in itertools.combinations(selected,size):
                    previous=mask^sum(1<<j for j in nodes)
                    if reachable[previous] and values[mask]>values[previous]+1e-9:reachable[mask]=True
                    best_floor[mask]=max(best_floor[mask],min(best_floor[previous],values[mask]))
        out.append(dict(order=order,strictly_improving_correction_path=reachable[-1],
            minimum_drop_below_center=float(max(0.,values[0]-best_floor[-1]))))
    return dict(oracle_error_coordinates=indices,vertices=len(words),center_log_weight=float(values[0]),
        actual_log_weight=float(values[-1]),actual_rank=1+int(np.count_nonzero(values>values[-1]+1e-9)),
        corrected_coordinates_only=True,paths=out,seconds=time.perf_counter()-tick)


def correction_branch_rank(landscape,center,actual,max_dimension=12):
    tick=time.perf_counter();target=landscape.coordinate(actual);errors=center^target
    indices=[j for j in range(landscape.rank) if errors>>j&1]
    if len(indices)>max_dimension:raise ValueError('Oracle cube exceeds declared diagnostic cap')
    coordinates=[center^sum(((mask>>j)&1)<<position for j,position in enumerate(indices))
                 for mask in range(1<<len(indices))]
    _,values=landscape.physical(coordinates);masks,matrix=landscape.moves(2)
    infinity=len(masks)+1;cost=[infinity]*len(values);cost[0]=0;previous={};rank_comparisons=0
    for start in range(0,len(values),64):
        terms=np.array([landscape.terms(value) for value in coordinates[start:start+64]])
        gains=-2.*(terms@matrix)
        for local,parent in enumerate(range(start,min(start+64,len(values)))):
            if cost[parent]==infinity:continue
            ordered=np.sort(gains[local]);remaining=[j for j in range(len(indices)) if not parent>>j&1]
            for size in (1,2):
                for nodes in itertools.combinations(remaining,size):
                    child=parent|sum(1<<j for j in nodes);gain=values[child]-values[parent]
                    if gain<=1e-9:continue
                    rank=1+len(ordered)-int(np.searchsorted(ordered,gain+1e-9,side='right'));rank_comparisons+=1
                    new=max(cost[parent],rank)
                    if new<cost[child]:cost[child]=new;previous[child]=(parent,rank)
    path=[];node=len(values)-1
    if cost[node]!=infinity:
        while node:
            parent,rank=previous[node];path.append(dict(parent=parent,child=node,rank=rank,
                parent_coordinate=coordinates[parent],child_coordinate=coordinates[node],
                parent_log_weight=float(values[parent]),child_log_weight=float(values[node])))
            node=parent
        path.reverse()
    return dict(oracle=True,error_coordinates=indices,vertices=len(values),neighbours=len(masks),
        minimum_maximum_local_rank=cost[-1] if cost[-1]!=infinity else None,path=path,
        rank_comparisons=rank_comparisons,symbol_gain_terms=len(values)*matrix.size,seconds=time.perf_counter()-tick)


def panel(source,basis,reference,out,beam=False):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    paths=[Path(__file__),Path(__file__).with_name('diagnose_cell_affine_basis.py'),ROOT/'tests/polar_cell_basis_landscape_test.py']
    inputs=[source/'contexts.json',basis/'queries.jsonl',reference/'diagnostics.json']
    design=dict(scope='Oracle actual-companion conditional contexts; no truth in basis/ascent decisions.',
        source=str(source),basis=str(basis),reference=str(reference),orders=[1,2],max_steps=32,keep=128,
        starts=['basis_mode','basis_radius2_best','scl128_best'],oracle_cube_max_dimension=12,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    if beam:
        for key in ('orders','max_steps','oracle_cube_max_dimension'):design.pop(key)
        design.update(query='physical_basis_beam',width=8,rounds=8,
            scope='Post-landscape declared beam on all six oracle companion contexts; no oracle error coordinates used.')
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for p in paths:shutil.copy2(p,out/'sources'/p.name)
    contexts={r['seed']:r for r in json.loads(inputs[0].read_text())}
    controls={r['seed']:r for r in json.loads(inputs[2].read_text())}
    records=0
    with (out/'queries.jsonl').open('x') as handle:
        for line in inputs[1].read_text().splitlines():
            row=json.loads(line);meta=row['meta']
            if meta['radius']!=2:continue
            context=contexts[row['seed']];role=row['fixed_role'];actual=context['actual_pair']
            code=PolarCode(context['payload_bits'],context['code_length'],context['crc_bits'])
            channel_path=source/context['input_file']
            if hashlib.sha256(channel_path.read_bytes()).hexdigest()!=context['input_sha256']:raise ValueError('Changed channel')
            with np.load(channel_path) as data:channels=data['channels']
            factors=conditional_factors(code,channels,actual[role],role)
            tick=time.perf_counter();landscape=Landscape(code,factors,meta);setup_seconds=time.perf_counter()-tick
            control=controls[row['seed']]['oracle_true_companion'][role]
            starts=[landscape.word(meta['center']),row['words'][0],control['pairs'][0][1-role]]
            runs=[]
            if beam:
                runs=[landscape.beam(starts,design['width'],design['rounds'],design['keep'])];cube=None
                runs[0]['true_rank']=runs[0]['words'].index(actual[1-role])+1 if actual[1-role] in runs[0]['words'] else None
            else:
                for label,start in zip(design['starts'],starts):
                    for order in design['orders']:
                        result=landscape.ascent(start,order,design['max_steps'],design['keep'])
                        result['start']=label
                        result['true_rank']=result['words'].index(actual[1-role])+1 if actual[1-role] in result['words'] else None
                        result['final_true_distance']=(result['path'][-1]['coordinate']^landscape.coordinate(actual[1-role])).bit_count()
                        runs.append(result)
                cube=error_cube(landscape,meta['center'],actual[1-role],design['oracle_cube_max_dimension'])
            result=dict(seed=row['seed'],frame=row['frame'],fixed_role=role,oracle_companion=True,
                setup_seconds=setup_seconds,scl128_seed_seconds=control['meta']['total_query_seconds'],
                basis_seed_seconds=meta['seconds'],runs=runs,oracle_cube=cube)
            handle.write(json.dumps(result,allow_nan=False)+'\n');handle.flush();records+=1
            print(row['seed'],role,'ranks',[r['true_rank'] for r in runs],
                  'work',[r.get('steps',r.get('expansions')) for r in runs],'cube',cube and cube['paths'],flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=records))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','basis','reference','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--beam',action='store_true')
    args=parser.parse_args();panel(args.source,args.basis,args.reference,args.out,args.beam)
