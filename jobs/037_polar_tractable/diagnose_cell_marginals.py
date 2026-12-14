"""Exact scalar cell marginals by bounded Fourier series; their coordinate product is approximate joint evidence."""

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
from scipy.special import erfc, erfcinv, logsumexp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from diagnose_cell_beam import State, gaussian_score, run
from diagnose_cell_controls import full_score
from diagnose_cell_likelihood import load_case


def cell_characteristic(model,cell,frequencies):
    frequencies=np.asarray(frequencies,dtype=float)
    if frequencies.ndim!=1 or not np.isfinite(frequencies).all():raise ValueError('Finite frequency vector required')
    result=np.ones((model.n,len(frequencies)),dtype=complex)
    means=cell.signs*np.array([key==0 for key in cell.keys])
    for pattern in cell.patterns:
        positions=model.positions[pattern];amplitudes=model.amplitudes[pattern]
        if len(np.unique(positions))!=len(positions):raise ValueError('Require distinct coordinates within each ODMA support')
        angles=amplitudes[:,None]*frequencies
        result[positions]+=(np.cos(angles)-1.+1j*means[:,None]*np.sin(angles))/len(cell.patterns)
    return result


def cell_radius(model,cell):
    radius=np.zeros(model.n)
    for pattern in cell.patterns:np.maximum.at(radius,model.positions[pattern],np.abs(model.amplitudes[pattern]))
    return radius


class ScalarMarginals:
    def observation(self):return self.scenario.y

    def radius_for(self,cell):return cell_radius(self.scenario.model,cell)

    def characteristic_for(self,cell,frequencies):return cell_characteristic(self.scenario.model,cell,frequencies)

    def __init__(self,scenario,cells,states,margin=9.,tail_tolerance=1e-13,roundoff_scaled=1e-10,minimum_distance=0.):
        tick=time.perf_counter();self.scenario=scenario;self.cells=cells;self.work=Counter()
        self.y=self.observation()
        self.sigma=math.sqrt(scenario.noise_var)
        if margin<=0 or not 0<tail_tolerance*self.sigma*math.sqrt(2*math.pi)<1 or roundoff_scaled<0:
            raise ValueError('Invalid numerical controls')
        if not math.isfinite(minimum_distance) or minimum_distance<0:raise ValueError('Invalid common distance bound')
        radii={key:self.radius_for(cell) for key,cell in cells.items()}
        self.radius=radii
        distance=max(float(np.max(np.abs(self.y)+sum((count*radii[key] for key,count in state.counts.items()),
                                                        np.zeros(scenario.model.n)))) for state in states)
        distance=max(distance,minimum_distance)
        self.period=distance+margin*self.sigma
        self.order=math.ceil(self.period/(math.sqrt(2)*math.pi*self.sigma)*
                             float(erfcinv(tail_tolerance*self.sigma*math.sqrt(2*math.pi))))
        self.frequencies=2*math.pi*np.arange(self.order+1)/self.period
        self.tail_bound=float(erfc(math.sqrt(2)*math.pi*self.sigma*self.order/self.period)/(self.sigma*math.sqrt(2*math.pi)))
        gap=self.period-distance
        ratio=math.exp(-(2*gap*self.period+self.period**2)/(2*scenario.noise_var))
        self.alias_bound=2*math.exp(-gap**2/(2*scenario.noise_var))/(self.sigma*math.sqrt(2*math.pi)*(1-ratio))
        self.roundoff_allowance=roundoff_scaled/self.sigma
        self.characteristics={key:self.characteristic_for(cell,self.frequencies) for key,cell in cells.items()}
        self.kernel=np.exp(-.5*scenario.noise_var*self.frequencies**2-1j*self.y[:,None]*self.frequencies)
        self.kernel[:,1:]*=2.
        self.work['pattern_symbol_frequency_entries']=sum(len(cell.patterns)*scenario.model.code.n*(self.order+1)
                                                        for cell in cells.values())
        self.setup_seconds=time.perf_counter()-tick
        self.cache_bytes=sum(value.nbytes for value in self.characteristics.values())+self.kernel.nbytes

    def evaluate(self,state):
        tick=time.perf_counter();product=np.ones_like(self.kernel)
        for key,count in state.counts.items():
            if int(count)!=count or count<1:raise ValueError('Positive integer occupancies required')
            product*=self.characteristics[key]**count
            self.work['complex_power_entries']+=product.size;self.work['complex_product_entries']+=product.size
        estimate=np.real(np.sum(self.kernel*product,axis=1))/self.period
        self.work['integration_terms']+=product.size;self.work['state_queries']+=1
        upper=estimate+self.tail_bound+self.roundoff_allowance
        lower=np.maximum(0.,estimate-self.tail_bound-self.alias_bound-self.roundoff_allowance)
        if np.any(upper<=0):raise FloatingPointError('Fourier result violates declared error allowance')
        # Jensen supplies a valid positive scalar floor when cancellation prevents resolving a tiny density.
        jensen=-.5*math.log(2*math.pi*self.scenario.noise_var)-(
            (self.y-state.mean)**2+state.variance-self.scenario.noise_var)/(2*self.scenario.noise_var)
        log_lower=np.log(lower,where=lower>0,out=np.full_like(lower,-np.inf))
        log_lower=np.maximum(log_lower,jensen);log_upper=np.log(upper)
        if np.any(log_lower>log_upper+1e-8):raise FloatingPointError('Fourier interval contradicts Jensen floor')
        midpoint=(lower+upper)/2
        return dict(score=state.log_prior+float(np.log(midpoint).sum()),
            score_lower=state.log_prior+float(log_lower.sum()),score_upper=state.log_prior+float(log_upper.sum()),
            density=estimate.tolist(),density_lower=lower.tolist(),density_upper=upper.tolist(),
            nonpositive_estimates=int(np.count_nonzero(estimate<=0)),unresolved_relative=int(np.count_nonzero(lower==0)),
            minimum_estimate=float(estimate.min()),seconds=time.perf_counter()-tick)

    def metadata(self):
        return dict(period=self.period,order=self.order,frequencies=len(self.frequencies),tail_bound=self.tail_bound,
            alias_bound=self.alias_bound,roundoff_allowance=self.roundoff_allowance,
            formal_roundoff_certificate=False,setup_seconds=self.setup_seconds,cache_bytes=self.cache_bytes,work=dict(self.work))


def frozen_candidates(scenario,record,priority):
    snapshots=[]
    def observer(step,cells,states,trace):
        snapshots.append((dict(cells),list(states),dict(trace)));del snapshots[:-2]
    _,meta=run(scenario,width=32,max_refinements=record['first_truth_loss']['step'],priority=priority,
               pattern_split=record['split'],observer=observer)
    old_cells,parents,_=snapshots[-2];trace=snapshots[-1][2]
    parent_id=trace['parent_id'];left,right=trace['child_ids']
    children,rho=old_cells[parent_id].split(trace['character'],record['split'])
    cells={**old_cells,left:children[0],right:children[1]}
    moments={key:cell.moments(scenario.model,full=True) for key,cell in cells.items()}
    candidates=[];parent_indices=[];covariances=[]
    for index,parent in enumerate(parents):
        count=parent.counts.get(parent_id,0)
        for t in range(count+1):
            prior=parent.log_prior
            if count:prior+=math.lgamma(count+1)-math.lgamma(t+1)-math.lgamma(count-t+1)+t*math.log(rho)+(count-t)*math.log1p(-rho)
            counts={key:value for key,value in parent.counts.items() if key!=parent_id}
            if t:counts[left]=t
            if count-t:counts[right]=count-t
            mean=sum((value*moments[key][0] for key,value in counts.items()),np.zeros(scenario.model.n))
            covariance=scenario.noise_var*np.eye(scenario.model.n)+sum(
                (value*moments[key][1] for key,value in counts.items()),np.zeros((scenario.model.n,scenario.model.n)))
            variance=np.diag(covariance)
            candidates.append(State(counts,mean,variance,prior,gaussian_score(scenario.y,mean,variance,prior)))
            covariances.append(covariance);parent_indices.append(index)
    return cells,candidates,covariances,parents,parent_indices,trace,meta['seconds']


def rank_interval(rows,index):
    lower=1+sum(j!=index and row['score_lower']>rows[index]['score_upper'] for j,row in enumerate(rows))
    upper=1+sum(j!=index and row['score_upper']>=rows[index]['score_lower'] for j,row in enumerate(rows))
    return [lower,upper]


def panel(out):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    specifications=[('results/polar_cell_beam_2026-11-05_small','balanced','mass_entropy'),
                    ('results/polar_cell_beam_2026-11-05_density_small','isolate','density')]
    selected=[]
    for source,split,priority in specifications:
        for record in map(json.loads,(ROOT/source/'frames.jsonl').read_text().splitlines()):
            if record['split']==split and not record['oracle']:selected.append((source,priority,record))
    paths=[Path(__file__),ROOT/'tests/polar_cell_marginals_test.py',ROOT/'framework/polar_tractable.py',
           *(Path(__file__).with_name(name) for name in ('diagnose_cell_beam.py','diagnose_cell_controls.py','diagnose_cell_likelihood.py'))]
    design=dict(scope='Eight archived small-B first-loss cuts; all children and original source priors unchanged.',
        cases=[dict(source=source,priority=priority,seed=r['seed'],snr=r['snr'],frame=r['frame'],cut=r['first_truth_loss'])
               for source,priority,r in selected],margin=9.,tail_tolerance=1e-13,roundoff_scaled=1e-10,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        input_sha256={str(ROOT/source/'frames.jsonl'):hashlib.sha256((ROOT/source/'frames.jsonl').read_bytes()).hexdigest()
                      for source,_,_ in specifications})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for p in paths:shutil.copy2(p,out/'sources'/p.name)
    records=0
    with (out/'cuts.jsonl').open('x') as handle:
        for source,priority,record in selected:
            scenario,labels=load_case(record,False)
            cells,states,covariances,parents,parent_indices,trace,extraction=frozen_candidates(scenario,record,priority)
            engine=ScalarMarginals(scenario,cells,states+parents)
            results=[engine.evaluate(state) for state in states]
            parent_results=[engine.evaluate(state) for state in parents]
            tick=time.perf_counter();full=[full_score(scenario.y,state.mean,cov,state.log_prior) for state,cov in zip(states,covariances)]
            full_seconds=time.perf_counter()-tick
            truth=Counter()
            for word in labels:
                matches=[key for key,cell in cells.items() if key!=trace['parent_id'] and cell.contains(scenario.model,word)]
                if len(matches)!=1:raise AssertionError('Truth not uniquely covered at declared first-loss cut')
                truth[matches[0]]+=1
            indices=[j for j,state in enumerate(states) if state.counts==truth]
            if len(indices)!=1:raise AssertionError('Expected one compatible unpruned child')
            index=indices[0];scores=[row['score'] for row in results];parent_index=parent_indices[index]
            children=[j for j,p in enumerate(parent_indices) if p==parent_index]
            row=dict(seed=record['seed'],snr=record['snr'],frame=record['frame'],priority=priority,cut=trace,
                y_sha256=record['y_sha256'],geometry_sha256=record['geometry_sha256'],true_child=index,
                ranks=dict(diagonal=1+sum(state.score>states[index].score+1e-9 for state in states),
                    full=1+sum(value>full[index]+1e-9 for value in full),
                    marginal=1+sum(value>scores[index]+1e-9 for value in scores),
                    marginal_interval=rank_interval(results,index)),
                cells=[dict(id=key,patterns=cell.patterns,keys=cell.keys,signs=cell.signs.tolist(),free=cell.free,path=cell.path)
                       for key,cell in cells.items()],
                states=[dict(counts=state.counts,prior=state.log_prior,diagonal=state.score,full=full[j],marginal=results[j])
                        for j,state in enumerate(states)],
                parents=[dict(counts=state.counts,prior=state.log_prior,marginal=result) for state,result in zip(parents,parent_results)],
                parent_indices=parent_indices,true_parent_refinement_gap=float(logsumexp([scores[j] for j in children])-parent_results[parent_index]['score']),
                numerical=engine.metadata(),marginal_seconds=engine.setup_seconds+sum(r['seconds'] for r in results+parent_results),
                full_covariance_seconds=full_seconds,source_extraction_seconds=extraction)
            handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();records+=1
            print(record['seed'],record['snr'],record['frame'],priority,'ranks',row['ranks'],
                  'seconds',row['marginal_seconds'],'frequencies',len(engine.frequencies),flush=True)
    (out/'complete.json').write_text(json.dumps(dict(status='finished',records=records))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();panel(args.out)
