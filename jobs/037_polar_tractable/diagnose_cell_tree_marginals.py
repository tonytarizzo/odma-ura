"""Normalized spanning-tree marginal approximation on fixed grouped-search cuts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_cell_marginals import ROOT, rank_interval
from diagnose_cell_pair_marginals import PairMarginals, forest_degrees, pair_guide, restore_cut


def projected_characteristic(model,cell,coordinates,weights,frequencies,work=None):
    """Exact one-dimensional projection on at most four physical coordinates; enumerate only their character rank."""
    weights=np.asarray(weights,dtype=float);frequencies=np.asarray(frequencies,dtype=float)
    if not 1<=len(coordinates)<=4 or len(set(coordinates))!=len(coordinates) or any(not 0<=i<model.n for i in coordinates):
        raise ValueError('Require one to four distinct valid coordinates')
    if weights.shape!=(len(coordinates),) or frequencies.ndim!=1 or not np.isfinite(weights).all() or not np.isfinite(frequencies).all():
        raise ValueError('Finite projection weights and frequency vector required')
    if work is None:work=Counter()
    coefficients=dict(zip(coordinates,weights));result=np.zeros(len(frequencies),dtype=complex)
    for pattern in cell.patterns:
        local=[j for j,coordinate in enumerate(model.positions[pattern]) if coordinate in coefficients and coefficients[coordinate]!=0]
        basis={};masks=[]
        for j in local:
            key=cell.keys[j];mask=0
            while key:
                pivot=key.bit_length()-1
                if pivot in basis:
                    row,bit=basis[pivot];key^=row;mask^=bit
                else:
                    bit=1<<len(basis);basis[pivot]=(key,bit);mask^=bit;break
            masks.append(mask)
        values=[]
        for assignment in range(1<<len(basis)):
            values.append(sum(coefficients[model.positions[pattern,j]]*model.amplitudes[pattern,j]*cell.signs[j]
                              *(1-2*((mask&assignment).bit_count()%2)) for j,mask in zip(local,masks)))
        result+=np.exp(1j*np.array(values)[:,None]*frequencies).mean(0)/len(cell.patterns)
        work['support_positions_scanned']+=model.code.n;work['local_sign_assignments']+=len(values)
        work['frequency_atom_entries']+=len(values)*len(frequencies)
    return result


def maximum_tree(n,candidates):
    roots=list(range(n));pairs=[];values=[]
    def find(i):
        while roots[i]!=i:i=roots[i]
        return i
    for value,i,j in sorted(candidates,key=lambda row:(-row[0],row[1],row[2])):
        if i==j or not 0<=i<n or not 0<=j<n or not np.isfinite(value):raise ValueError('Invalid weighted edge')
        a,b=find(i),find(j)
        if a!=b:
            roots[a]=b;pairs.append((i,j));values.append(value)
            if len(pairs)==n-1:break
    if len(pairs)!=n-1:raise ValueError('Weighted graph must connect all coordinates')
    return pairs,values


def select_tree(scenario,cells,parents):
    tick=time.perf_counter();candidates,meta=pair_guide(scenario,cells,parents)
    pairs,values=maximum_tree(scenario.model.n,candidates);degree=forest_degrees(scenario.model.n,pairs)
    return pairs,dict(meta,seconds=time.perf_counter()-tick,guide_values=values,degree=degree.tolist())


def panel(out):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    source=ROOT/'results/polar_cell_marginals_2026-11-05/cuts.jsonl'
    records=[json.loads(line) for line in source.read_text().splitlines()]
    paths=[Path(__file__),ROOT/'tests/polar_cell_tree_marginals_test.py',ROOT/'tests/polar_cell_pair_marginals_test.py',
        ROOT/'framework/polar_tractable.py',*(Path(__file__).with_name(name) for name in ('diagnose_cell_pair_marginals.py',
        'diagnose_cell_marginals.py','diagnose_cell_beam.py','diagnose_cell_controls.py','diagnose_cell_likelihood.py'))]
    design=dict(scope='Same eight AW cuts and priors; common 255-edge tree on all 256 coordinates.',
        selection='Kruskal maximum spanning tree using AX parent fourth/covariance guide, descending weight then lexicographic edge order.',
        numerical=dict(margin=9.,tail_tolerance=1e-13,roundoff_scaled=1e-10),
        target='Product of tree pair marginals divided by repeated scalar marginals, not the full joint likelihood.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        input_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()},
        cases=[{key:r[key] for key in ('seed','snr','frame','priority')} for r in records])
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for path in paths:shutil.copy2(path,out/'sources'/path.name)
    with (out/'cuts.jsonl').open('x') as handle:
        for record in records:
            tick=time.perf_counter();scenario,cells,states,parents=restore_cut(record);restore_seconds=time.perf_counter()-tick
            pairs,selection=select_tree(scenario,cells,parents)
            print('Starting',record['seed'],record['snr'],record['frame'],record['priority'],len(states),'children',flush=True)
            tick=time.perf_counter();engine=PairMarginals(scenario,cells,states+parents,pairs,forest=True,**design['numerical'])
            rows,scalars=engine.evaluate_all(states+parents);seconds=time.perf_counter()-tick
            delta=max(abs(row['score']-old['marginal']['score']) for row,old in zip(scalars,record['states']+record['parents']))
            if delta>1e-8:raise AssertionError('Scalar control does not reproduce archived score')
            index=record['true_child'];children=rows[:len(states)];scores=[row['score'] for row in children]
            parent_index=record['parent_indices'][index];siblings=[j for j,p in enumerate(record['parent_indices']) if p==parent_index]
            row=dict(seed=record['seed'],snr=record['snr'],frame=record['frame'],priority=record['priority'],cut=record['cut'],
                true_child=index,children=len(states),selection=selection,scalar_replay_maximum_error=delta,
                ranks=dict(**record['ranks'],tree=1+sum(value>scores[index]+1e-9 for value in scores),
                           tree_interval=rank_interval(children,index)),
                results=children,parents=rows[len(states):],numerical=engine.metadata(),
                true_parent_refinement_gap=float(logsumexp([scores[j] for j in siblings])-rows[len(states)+parent_index]['score']),
                restore_seconds=restore_seconds,evaluator_seconds=seconds)
            handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
            print('Finished',record['seed'],record['snr'],record['frame'],record['priority'],row['ranks'],
                  'selection',selection['seconds'],'evaluate',seconds,flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=len(records)))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();panel(args.out)
