"""Disjoint exact two-coordinate marginals as a frozen grouped-score diagnostic, not a full joint likelihood."""

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import logsumexp

from diagnose_cell_beam import Cell, State, gaussian_score
from diagnose_cell_likelihood import load_case
from diagnose_cell_marginals import ROOT, ScalarMarginals, rank_interval


def cell_fourth(model,cell):
    """Centered mixed fourth cumulants; no payload enumeration."""
    mean,covariance=cell.moments(model,full=True)
    raw21=np.zeros_like(covariance);raw22=np.zeros_like(covariance)
    sign_mean=cell.signs*np.array([key==0 for key in cell.keys])
    for pattern in cell.patterns:
        positions=model.positions[pattern];amplitudes=model.amplitudes[pattern]
        block=np.ix_(positions,positions)
        raw21[block]+=np.outer(amplitudes**2,amplitudes*sign_mean)/len(cell.patterns)
        raw22[block]+=np.outer(amplitudes**2,amplitudes**2)/len(cell.patterns)
    variance=np.diag(covariance);second=variance+mean**2;raw11=covariance+np.outer(mean,mean)
    centered=(raw22-2*mean[None,:]*raw21-2*mean[:,None]*raw21.T
              +np.outer(second,mean**2)+np.outer(mean**2,second)+4*np.outer(mean,mean)*raw11
              -3*np.outer(mean**2,mean**2))
    return covariance,centered-np.outer(variance,variance)-2*covariance**2


def pair_guide(scenario,cells,parents):
    tick=time.perf_counter();n=scenario.model.n
    if not parents:raise ValueError('Nonempty parent list required')
    keys=set().union(*(parent.counts for parent in parents))
    moments={key:cell_fourth(scenario.model,cells[key]) for key in keys}
    weights=np.exp(np.array([state.score for state in parents])-logsumexp([state.score for state in parents]))
    guide=np.zeros((n,n));work=Counter()
    for parent,weight in zip(parents,weights):
        covariance=scenario.noise_var*np.eye(n);fourth=np.zeros((n,n))
        for key,m in parent.counts.items():
            covariance+=m*moments[key][0];fourth+=m*moments[key][1]
            work['parent_cell_matrix_entries']+=n*n
        guide+=weight*(np.abs(fourth)+2*covariance**2)/np.outer(np.diag(covariance),np.diag(covariance))
    candidates=sorted(((float(guide[i,j]),i,j) for i in range(n) for j in range(i+1,n)),key=lambda x:(-x[0],x[1],x[2]))
    work['pattern_symbol_pair_entries']=sum(len(cells[key].patterns)*scenario.model.code.n**2 for key in keys)
    work['candidate_pairs']=n*(n-1)//2
    return candidates,dict(seconds=time.perf_counter()-tick,parent_weights=weights.tolist(),
        moment_cache_bytes=sum(a.nbytes+b.nbytes for a,b in moments.values()),work=dict(work))


def select_pairs(scenario,cells,parents,count=8):
    tick=time.perf_counter()
    if not isinstance(count,int) or not 0<=2*count<=scenario.model.n:raise ValueError('Invalid pair count')
    candidates,meta=pair_guide(scenario,cells,parents)
    pairs=[];selected=[];used=set()
    for value,i,j in candidates:
        if len(pairs)==count:break
        if i not in used and j not in used:pairs.append((i,j));selected.append(value);used.update((i,j))
    return pairs,dict(meta,seconds=time.perf_counter()-tick,guide_values=selected)


def forest_degrees(n,pairs):
    roots=list(range(n));degree=np.zeros(n,dtype=int)
    def find(i):
        while roots[i]!=i:i=roots[i]
        return i
    for pair in pairs:
        if len(pair)!=2 or any(not 0<=i<n for i in pair):raise ValueError('Valid coordinate pairs required')
        i,j=pair;a,b=find(i),find(j)
        if a==b:raise ValueError('Edges must form an acyclic forest')
        roots[a]=b;degree[i]+=1;degree[j]+=1
    return degree


def support_lookup(model):
    lookup=np.full((len(model.positions),model.n),-1,dtype=int)
    for pattern,positions in enumerate(model.positions):
        if len(np.unique(positions))!=len(positions):raise ValueError('Distinct positions required in each support')
        lookup[pattern,positions]=np.arange(len(positions))
    return lookup


def pair_characteristic(model,cell,pair,left,right,lookup=None,scalar=None,work=None):
    i,j=pair;left=np.asarray(left,dtype=float);right=np.asarray(right,dtype=float)
    if i==j or not 0<=i<model.n or not 0<=j<model.n:raise ValueError('Distinct valid coordinates required')
    if left.ndim!=1 or right.ndim!=1 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Finite frequency vectors required')
    if lookup is None:lookup=support_lookup(model)
    if work is None:work=Counter()
    if scalar is None:
        first=np.ones(len(left),dtype=complex);second=np.ones(len(right),dtype=complex)
        for pattern in cell.patterns:
            for coordinate,frequencies,value in ((i,left,first),(j,right,second)):
                local=lookup[pattern,coordinate]
                if local>=0:
                    angle=model.amplitudes[pattern,local]*frequencies
                    mu=cell.signs[local]*(cell.keys[local]==0)
                    value+=(np.cos(angle)-1+1j*mu*np.sin(angle))/len(cell.patterns)
        scalar=first,second
    result=scalar[0][:,None]+scalar[1][None,:]-1
    for pattern in cell.patterns:
        a,b=lookup[pattern,[i,j]]
        if a<0 or b<0:continue
        x=model.amplitudes[pattern,a]*left;y=model.amplitudes[pattern,b]*right
        cx,sx=np.cos(x)-1,np.sin(x);cy,sy=np.cos(y)-1,np.sin(y)
        mu=cell.signs[a]*(cell.keys[a]==0);nu=cell.signs[b]*(cell.keys[b]==0)
        joint=cell.signs[a]*cell.signs[b]*(cell.keys[a]==cell.keys[b])
        result+=(np.outer(cx,cy)+1j*mu*np.outer(sx,cy)+1j*nu*np.outer(cx,sy)-joint*np.outer(sx,sy))/len(cell.patterns)
        work['overlap_pattern_frequency_entries']+=result.size
    work['cell_pair_queries']+=1
    return result


class PairMarginals:
    def __init__(self,scenario,cells,states,pairs,*,forest=False,**numerical):
        flat=[coordinate for pair in pairs for coordinate in pair]
        if any(len(pair)!=2 for pair in pairs) or (not forest and len(set(flat))!=len(flat)) or any(not 0<=v<scenario.model.n for v in flat):
            raise ValueError('Disjoint valid coordinate pairs required')
        self.scalar_exponents=1-forest_degrees(scenario.model.n,pairs)
        self.scalar=ScalarMarginals(scenario,cells,states,**numerical)
        self.scenario=scenario;self.cells=cells;self.pairs=list(pairs);self.work=Counter();self.blocks=[]
        self.lookup=support_lookup(scenario.model)
        c=1/(self.scalar.sigma*math.sqrt(2*math.pi));a=self.scalar.alias_bound
        self.alias_bound=2*c*a+a*a
        self.tail_bound=2*self.scalar.tail_bound*(1/self.scalar.period+c)
        self.roundoff_allowance=self.scalar.roundoff_allowance/self.scalar.sigma
        self.peak_cache_bytes=self.scalar.cache_bytes+self.lookup.nbytes

    def evaluate_all(self,states):
        tick=time.perf_counter();s=self.scenario;engine=self.scalar
        scalar_rows=[engine.evaluate(state) for state in states]
        self.scalar_seconds=time.perf_counter()-tick
        coefficients=self.scalar_exponents;positive=np.maximum(coefficients,0);negative=np.minimum(coefficients,0)
        rows=[]
        for state,row in zip(states,scalar_rows):
            lower=np.array(row['density_lower']);upper=np.array(row['density_upper'])
            jensen=-.5*math.log(2*math.pi*s.noise_var)-((s.y-state.mean)**2+state.variance-s.noise_var)/(2*s.noise_var)
            loglower=np.maximum(np.log(lower,where=lower>0,out=np.full_like(lower,-np.inf)),jensen)
            logupper=np.log(upper)
            rows.append(dict(score=state.log_prior+float(np.sum(coefficients*np.log((lower+upper)/2))),
                score_lower=state.log_prior+float(np.sum(positive*loglower+negative*logupper)),
                score_upper=state.log_prior+float(np.sum(positive*logupper+negative*loglower)),pairs=[],
                scalar_unresolved_remaining=int(np.count_nonzero((lower==0)&(coefficients!=0)))))
        left=engine.frequencies;right=np.concatenate((-left[:0:-1],left))
        for pair in self.pairs:
            tick=time.perf_counter();i,j=pair
            cache={key:pair_characteristic(s.model,cell,pair,left,right,self.lookup,
                (engine.characteristics[key][i],np.concatenate((engine.characteristics[key][j,:0:-1].conj(),
                 engine.characteristics[key][j]))),self.work) for key,cell in self.cells.items()}
            kernel=np.exp(-.5*s.noise_var*(left[:,None]**2+right[None,:]**2)
                          -1j*(s.y[i]*left[:,None]+s.y[j]*right[None,:]));kernel[1:]*=2
            cache_bytes=sum(value.nbytes for value in cache.values())+kernel.nbytes
            self.peak_cache_bytes=max(self.peak_cache_bytes,engine.cache_bytes+self.lookup.nbytes+cache_bytes)
            setup=time.perf_counter()-tick;tick=time.perf_counter()
            for state,row in zip(states,rows):
                product=np.ones_like(kernel)
                for key,count in state.counts.items():
                    if int(count)!=count or count<1:raise ValueError('Positive integer occupancies required')
                    product*=cache[key]**count
                    self.work['complex_power_entries']+=product.size;self.work['complex_product_entries']+=product.size
                estimate=float(np.real(np.sum(kernel*product))/engine.period**2)
                self.work['integration_terms']+=product.size;self.work['state_pair_queries']+=1
                upper=estimate+self.tail_bound+self.roundoff_allowance
                lower=max(0.,estimate-self.tail_bound-self.alias_bound-self.roundoff_allowance)
                if upper<=0:raise FloatingPointError('Pair Fourier density violates error allowance')
                jensen=-math.log(2*math.pi*s.noise_var)-float(np.sum(
                    (s.y[[i,j]]-state.mean[[i,j]])**2+state.variance[[i,j]]-s.noise_var))/(2*s.noise_var)
                loglower=max(math.log(lower) if lower else -math.inf,jensen);logupper=math.log(upper)
                if loglower>logupper+1e-8:raise FloatingPointError('Pair Fourier interval contradicts Jensen')
                score=math.log((lower+upper)/2)
                row['score']+=score;row['score_lower']+=loglower;row['score_upper']+=logupper
                row['pairs'].append(dict(density=estimate,lower=lower,upper=upper,log_lower=loglower,log_upper=logupper))
            self.blocks.append(dict(pair=pair,setup_seconds=setup,evaluate_seconds=time.perf_counter()-tick,
                                    cache_bytes=cache_bytes,grid_entries=kernel.size))
            del cache,kernel,product
        return rows,scalar_rows

    def metadata(self):
        return dict(scalar=self.scalar.metadata(),scalar_evaluate_seconds=self.scalar_seconds,pairs=self.pairs,blocks=self.blocks,
            scalar_exponents=self.scalar_exponents.tolist(),
            tail_bound=self.tail_bound,alias_bound=self.alias_bound,roundoff_allowance=self.roundoff_allowance,
            formal_roundoff_certificate=False,peak_cache_bytes=self.peak_cache_bytes,work=dict(self.work))


def restore_cut(record):
    scenario,_=load_case(record,False)
    cells={r['id']:Cell(tuple(r['patterns']),tuple(r['keys']),np.array(r['signs']),r['free'],tuple(map(tuple,r['path'])))
           for r in record['cells']}
    moments={}
    for key,cell in cells.items():
        indices,mean,variance=cell.moments(scenario.model)
        mu=np.zeros(scenario.model.n);var=mu.copy();mu[indices]=mean;var[indices]=variance;moments[key]=(mu,var)
    def restore(row):
        counts={int(key):value for key,value in row['counts'].items()}
        mean=sum((count*moments[key][0] for key,count in counts.items()),np.zeros(scenario.model.n))
        variance=sum((count*moments[key][1] for key,count in counts.items()),np.full(scenario.model.n,scenario.noise_var))
        return State(counts,mean,variance,row['prior'],gaussian_score(scenario.y,mean,variance,row['prior']))
    return scenario,cells,[restore(row) for row in record['states']],[restore(row) for row in record['parents']]


def panel(out):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    source=ROOT/'results/polar_cell_marginals_2026-11-05/cuts.jsonl'
    records=[json.loads(line) for line in source.read_text().splitlines()]
    paths=[Path(__file__),ROOT/'tests/polar_cell_pair_marginals_test.py',ROOT/'framework/polar_tractable.py',
           *(Path(__file__).with_name(name) for name in ('diagnose_cell_marginals.py','diagnose_cell_beam.py',
                                                      'diagnose_cell_controls.py','diagnose_cell_likelihood.py'))]
    design=dict(scope='Same eight AW child sets and priors; eight disjoint joint-coordinate marginals.',
        pair_count=8,selection='Parent diagonal-Gaussian score weights; average (abs(kappa_iijj)+2*cov_ij^2)/(var_i*var_j); '
        'greedy disjoint pairs in descending guide order, lexicographic ties. No truth in selection or scoring.',
        margin=9.,tail_tolerance=1e-13,roundoff_scaled=1e-10,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        input_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()},
        cases=[{key:r[key] for key in ('seed','snr','frame','priority')} for r in records])
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for path in paths:shutil.copy2(path,out/'sources'/path.name)
    with (out/'cuts.jsonl').open('x') as handle:
        for record in records:
            tick=time.perf_counter();scenario,cells,states,parents=restore_cut(record);restore_seconds=time.perf_counter()-tick
            pairs,selection=select_pairs(scenario,cells,parents)
            tick=time.perf_counter();engine=PairMarginals(scenario,cells,states+parents,pairs)
            rows,scalars=engine.evaluate_all(states+parents);seconds=time.perf_counter()-tick
            delta=max(abs(row['score']-old['marginal']['score']) for row,old in zip(scalars,record['states']+record['parents']))
            if delta>1e-8:raise AssertionError('Scalar control does not reproduce archived score')
            index=record['true_child'];children=rows[:len(states)];scores=[row['score'] for row in children]
            parent_index=record['parent_indices'][index]
            siblings=[j for j,p in enumerate(record['parent_indices']) if p==parent_index]
            row=dict(seed=record['seed'],snr=record['snr'],frame=record['frame'],priority=record['priority'],cut=record['cut'],
                true_child=index,children=len(states),selection=selection,scalar_replay_maximum_error=delta,
                ranks=dict(**record['ranks'],pair=1+sum(value>scores[index]+1e-9 for value in scores),
                           pair_interval=rank_interval(children,index)),
                results=children,parents=rows[len(states):],numerical=engine.metadata(),
                true_parent_refinement_gap=float(logsumexp([scores[j] for j in siblings])-rows[len(states)+parent_index]['score']),
                restore_seconds=restore_seconds,evaluator_seconds=seconds)
            handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush()
            print(record['seed'],record['snr'],record['frame'],record['priority'],row['ranks'],
                  'selection',selection['seconds'],'evaluate',seconds,flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=len(records)))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();panel(args.out)
