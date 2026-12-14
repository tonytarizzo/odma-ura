"""Code-aware disjoint orthogonal blocks and exact projected-scalar group-score diagnostics."""

from collections import Counter, defaultdict
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_cell_beam import State, gaussian_score
from diagnose_cell_marginals import ROOT, ScalarMarginals, cell_characteristic, cell_radius, rank_interval
from diagnose_cell_pair_marginals import restore_cut

HADAMARD=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2


def four_circuits(keys,cap=100000):
    buckets=defaultdict(list)
    for i,j in itertools.combinations(range(len(keys)),2):
        if keys[i] and keys[j] and keys[i]!=keys[j]:buckets[keys[i]^keys[j]].append((i,j))
    circuits=set();comparisons=0
    for pairs in buckets.values():
        for first,second in itertools.combinations(pairs,2):
            comparisons+=1;indices=tuple(sorted(first+second))
            if len(set(indices))!=4 or len({keys[i] for i in indices})!=4:continue
            circuits.add(indices)
            if len(circuits)>cap:raise RuntimeError('Four-circuit cap exceeded; no partial selection is returned')
    return sorted(circuits),dict(output_pair_entries=len(keys)*(len(keys)-1)//2,collision_comparisons=comparisons)


def select_blocks(scenario,cells,parents,count=8):
    tick=time.perf_counter();model=scenario.model
    if not isinstance(count,int) or count<1 or count*4>model.n or not parents:raise ValueError('Invalid block count or parents')
    weights=np.exp(np.array([state.score for state in parents])-logsumexp([state.score for state in parents]))
    occupancy=Counter()
    for state,weight in zip(parents,weights):
        for key,m in state.counts.items():occupancy[key]+=float(weight*m)
    variance=sum((weight*state.variance for state,weight in zip(parents,weights)),np.zeros(model.n))
    cache={};scores=defaultdict(float);work=Counter()
    for key,mass in occupancy.items():
        cell=cells[key]
        if cell.keys not in cache:
            circuits,stats=four_circuits(cell.keys);cache[cell.keys]=circuits;work.update(stats)
        circuits=cache[cell.keys]
        for pattern in cell.patterns:
            for local in circuits:
                positions=model.positions[pattern,list(local)];block=tuple(sorted(map(int,positions)))
                score=mass/len(cell.patterns)*abs(float(np.prod(model.amplitudes[pattern,list(local)])))
                scores[block]+=score/math.sqrt(float(np.prod(variance[positions])))
                work['cell_pattern_circuit_entries']+=1
    blocks=[];selected=[];used=set()
    for block,score in sorted(scores.items(),key=lambda row:(-row[1],row[0])):
        if len(blocks)==count:break
        if not used.intersection(block):blocks.append(block);selected.append(score);used.update(block)
    if len(blocks)!=count:raise RuntimeError('Insufficient disjoint parity blocks; no undeclared fallback')
    work['distinct_physical_blocks']=len(scores);work['distinct_character_vectors']=len(cache)
    return blocks,dict(seconds=time.perf_counter()-tick,guide_values=selected,parent_weights=weights.tolist(),
                       expected_cell_occupancy=dict(occupancy),work=dict(work))


def block_law(model,cell,block,work=None):
    if work is None:work=Counter()
    values=[];probabilities=[];locations={coordinate:i for i,coordinate in enumerate(block)}
    for pattern in cell.patterns:
        active=[j for j,coordinate in enumerate(model.positions[pattern]) if coordinate in locations]
        keys=[cell.keys[j] for j in active];union=0
        for key in keys:union|=key
        span={0}
        while union:
            bit=union&-union;union^=bit
            image=sum(1<<j for j,key in enumerate(keys) if key&bit)
            if image not in span:span|={value^image for value in span}
            if len(span)==1<<len(keys):break
        for image in sorted(span):
            row=np.zeros(4)
            for j,local in enumerate(active):
                row[locations[int(model.positions[pattern,local])]]=model.amplitudes[pattern,local]*cell.signs[local]*(1-2*((image>>j)&1))
            values.append(row);probabilities.append(1/(len(cell.patterns)*len(span)))
        work['support_positions_scanned']+=model.code.n;work['local_sign_assignments']+=len(span)
    return np.array(values),np.array(probabilities)


def validate_transform(n,blocks,rotations):
    flat=[coordinate for block in blocks for coordinate in block]
    if len(blocks)!=len(rotations) or any(len(block)!=4 for block in blocks) or len(set(flat))!=len(flat):
        raise ValueError('Disjoint four-coordinate blocks and matching rotations required')
    if any(not 0<=i<n for i in flat):raise ValueError('Invalid coordinate')
    for rotation in rotations:
        if np.shape(rotation)!=(4,4) or not np.isfinite(rotation).all() or not np.allclose(rotation@rotation.T,np.eye(4),atol=1e-13,rtol=0):
            raise ValueError('Orthogonal four-dimensional rotations required')


def rotate(values,blocks,rotations):
    result=np.array(values,copy=True)
    for block,rotation in zip(blocks,rotations):result[...,list(block)]=np.asarray(values)[...,list(block)]@rotation.T
    return result


def common_distance(scenario,cells,states,coordinates):
    # Any unit-norm row on these coordinates is bounded by the entire selected-coordinate norm.
    observation=np.abs(scenario.y).copy();observation[coordinates]=np.linalg.norm(scenario.y[coordinates])
    radii={}
    for key,cell in cells.items():
        radius=cell_radius(scenario.model,cell)
        bound=max(float(np.linalg.norm(scenario.model.amplitudes[p,np.isin(scenario.model.positions[p],coordinates)]))
                  for p in cell.patterns)
        radius[coordinates]=bound;radii[key]=radius
    return max(float(np.max(observation+sum((m*radii[key] for key,m in state.counts.items()),
                                           np.zeros(scenario.model.n)))) for state in states)


class ProjectedMarginals(ScalarMarginals):
    def __init__(self,scenario,cells,states,blocks,rotations,**numerical):
        tick=time.perf_counter();validate_transform(scenario.model.n,blocks,rotations)
        self.source=scenario;self.blocks=list(blocks);self.rotations=list(rotations);self.projection_work=Counter()
        self.laws={};self.moments={};self.radii={};self.cell_ids={id(cell):key for key,cell in cells.items()}
        for key,cell in cells.items():
            laws=[];moments=[];radii=[]
            for block,rotation in zip(blocks,rotations):
                raw,probability=block_law(scenario.model,cell,block,self.projection_work);values=raw@rotation.T
                mean=probability@values;variance=probability@((values-mean)**2)
                laws.append((values,probability));moments.append((mean,variance));radii.append(np.max(np.abs(values),axis=0))
            self.laws[key]=laws;self.moments[key]=moments;self.radii[key]=radii
        self.transformed_y=rotate(scenario.y,blocks,rotations)
        prepared=[self.transform_state(state) for state in states]
        self.geometry_seconds=time.perf_counter()-tick
        super().__init__(scenario,cells,prepared,**numerical)
        self.law_cache_bytes=sum(values.nbytes+probability.nbytes for laws in self.laws.values() for values,probability in laws)

    def observation(self):return self.transformed_y

    def radius_for(self,cell):
        radius=cell_radius(self.source.model,cell)
        for block,values in zip(self.blocks,self.radii[self.cell_ids[id(cell)]]):radius[list(block)]=values
        return radius

    def characteristic_for(self,cell,frequencies):
        result=cell_characteristic(self.source.model,cell,frequencies)
        for block,(values,probability) in zip(self.blocks,self.laws[self.cell_ids[id(cell)]]):
            result[list(block)]=np.sum(probability[:,None,None]*np.exp(1j*values[:,:,None]*frequencies),axis=0)
            self.projection_work['atom_coordinate_frequency_entries']+=values.size*len(frequencies)
        return result

    def transform_state(self,state):
        mean=rotate(state.mean,self.blocks,self.rotations);variance=state.variance.copy()
        for index,block in enumerate(self.blocks):
            variance[list(block)]=self.source.noise_var+sum((count*self.moments[key][index][1] for key,count in state.counts.items()),np.zeros(4))
            self.projection_work['state_cell_variance_entries']+=4*len(state.counts)
        score=gaussian_score(self.transformed_y,mean,variance,state.log_prior)
        return State(state.counts,mean,variance,state.log_prior,score)

    def evaluate(self,state):return super().evaluate(self.transform_state(state))

    def metadata(self):
        return dict(super().metadata(),geometry_seconds=self.geometry_seconds,law_cache_bytes=self.law_cache_bytes,
                    projection_work=dict(self.projection_work))


def rotation_arms(blocks,seed=20261105):
    rng=np.random.default_rng(seed);haar=[]
    for _ in blocks:
        q,r=np.linalg.qr(rng.normal(size=(4,4)));haar.append(q*np.sign(np.diag(r))[None,:])
    coordinates=np.array([i for block in blocks for i in block]);shuffled=rng.permutation(coordinates).reshape(-1,4)
    return [('identity',blocks,[np.eye(4) for _ in blocks]),('parity_hadamard',blocks,[HADAMARD for _ in blocks]),
            ('same_blocks_haar',blocks,haar),('shuffled_hadamard',[tuple(map(int,b)) for b in shuffled],[HADAMARD for _ in blocks])]


def panel(out):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    source=ROOT/'results/polar_cell_marginals_2026-11-05/cuts.jsonl'
    records=[json.loads(line) for line in source.read_text().splitlines()]
    paths=[Path(__file__),ROOT/'tests/polar_cell_projected_marginals_test.py',ROOT/'framework/polar_tractable.py',
        *(Path(__file__).with_name(name) for name in ('diagnose_cell_marginals.py','diagnose_cell_pair_marginals.py',
        'diagnose_cell_tree_marginals.py','diagnose_cell_beam.py','diagnose_cell_controls.py','diagnose_cell_likelihood.py'))]
    design=dict(scope='Same eight AW cuts; eight disjoint affine-parity blocks, four matched-coordinate rotation arms.',
        selection='Minimal four-character circuits of common parent cells. Sum expected cell occupancy / pattern count times '
        'absolute amplitude product / square root of parent-average variance product. Greedy descending score, lexicographic ties.',
        block_count=8,circuit_cap=100000,control_seed=20261105,
        numerical=dict(margin=9.,tail_tolerance=1e-13,roundoff_scaled=1e-10),
        common_grid='Selected-coordinate norm bound shared by all arms, including shuffled grouping.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        input_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()},
        cases=[{key:r[key] for key in ('seed','snr','frame','priority')} for r in records])
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for p in paths:shutil.copy2(p,out/'sources'/p.name)
    with (out/'cuts.jsonl').open('x') as handle:
        for record in records:
            tick=time.perf_counter();scenario,cells,states,parents=restore_cut(record);restore_seconds=time.perf_counter()-tick
            blocks,selection=select_blocks(scenario,cells,parents);allstates=states+parents
            tick=time.perf_counter();distance=common_distance(scenario,cells,allstates,[i for b in blocks for i in b])
            distance_seconds=time.perf_counter()-tick;arms=[];index=record['true_child']
            for name,armblocks,rotations in rotation_arms(blocks):
                tick=time.perf_counter();engine=ProjectedMarginals(scenario,cells,allstates,armblocks,rotations,
                    minimum_distance=distance,**design['numerical'])
                results=[engine.evaluate(state) for state in allstates];seconds=time.perf_counter()-tick
                scores=[row['score'] for row in results[:len(states)]]
                tick=time.perf_counter()
                gauss=[engine.transform_state(state).score-scenario.model.n/2*math.log(2*math.pi) for state in states]
                gaussian_seconds=time.perf_counter()-tick
                parent=record['parent_indices'][index];siblings=[j for j,p in enumerate(record['parent_indices']) if p==parent]
                arm=dict(name=name,blocks=armblocks,rotations=[r.tolist() for r in rotations],results=results[:len(states)],
                    parents=results[len(states):],gaussian_scores=gauss,
                    rank=1+sum(value>scores[index]+1e-9 for value in scores),rank_interval=rank_interval(results[:len(states)],index),
                    gaussian_rank=1+sum(value>gauss[index]+1e-9 for value in gauss),numerical=engine.metadata(),evaluator_seconds=seconds,
                    gaussian_control_seconds=gaussian_seconds,
                    true_parent_refinement_gap=float(logsumexp([scores[j] for j in siblings])-results[len(states)+parent]['score']))
                arms.append(arm);print(record['seed'],record['snr'],record['frame'],record['priority'],name,arm['rank'],
                                      arm['rank_interval'],'Gaussian',arm['gaussian_rank'],'seconds',seconds,flush=True)
            row=dict(seed=record['seed'],snr=record['snr'],frame=record['frame'],priority=record['priority'],cut=record['cut'],
                true_child=index,children=len(states),baseline_ranks=record['ranks'],selection=selection,arms=arms,
                restore_seconds=restore_seconds,common_distance=distance,distance_seconds=distance_seconds)
            handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=len(records),arms=4))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();panel(args.out)
