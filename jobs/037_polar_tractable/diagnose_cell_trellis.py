"""Exact single-pattern count trellises and code-boundary audits; not a full ODMA receiver."""

from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import integer,independent


def basis(keys):
    pivots={}
    for key in keys:independent(int(key),pivots)
    for bit in sorted(pivots):
        for other in pivots:
            if other!=bit and pivots[other]>>bit&1:pivots[other]^=pivots[bit]
    return tuple(pivots[bit] for bit in sorted(pivots,reverse=True))


def null_basis(keys,b):
    rows=basis(keys);pivots=[row.bit_length()-1 for row in rows]
    return tuple((1<<free)|sum(((row>>free)&1)<<p for row,p in zip(rows,pivots))
                 for free in range(b) if free not in pivots)


def intersection(left,right,b):
    return basis(null_basis(null_basis(left,b)+null_basis(right,b),b))


def rank_profile(keys,order=None):
    keys=tuple(map(int,keys));order=tuple(range(len(keys))) if order is None else tuple(map(int,order))
    if sorted(order)!=list(range(len(keys))):raise ValueError('Coordinate order must be a permutation')
    ordered=[keys[i] for i in order];left=[0];right=[0];pivots={}
    for key in ordered:independent(key,pivots);left.append(len(pivots))
    dimension=len(pivots);pivots={}
    for key in reversed(ordered):independent(key,pivots);right.append(len(pivots))
    return np.array(left)+np.array(right[::-1])-dimension


def log10_histograms(rank,count):
    if rank<0 or count<0:raise ValueError('Nonnegative rank and occupancy required')
    q=1<<int(rank)
    return sum(math.log10(q+i) for i in range(count))-math.lgamma(count+1)/math.log(10)


def tree_profile(keys,order=None):
    keys=tuple(map(int,keys));order=tuple(range(len(keys))) if order is None else tuple(map(int,order))
    if sorted(order)!=list(range(len(keys))):raise ValueError('Coordinate order must be a permutation')
    ordered=[keys[i] for i in order];dimension=len(basis(keys));nodes=[]
    def visit(start,stop):
        inside=ordered[start:stop];outside=ordered[:start]+ordered[stop:]
        node=dict(start=start,stop=stop,edge_rank=len(basis(inside))+len(basis(outside))-dimension)
        if stop-start>1:
            middle=(start+stop)//2;left=ordered[start:middle];right=ordered[middle:stop]
            node['constraint_rank']=len(basis(left+right))+len(basis(left+outside))+len(basis(right+outside))-2*dimension
            visit(start,middle);visit(middle,stop)
        else:node['constraint_rank']=len(basis(inside))
        nodes.append(node)
    visit(0,len(keys))
    return dict(max_edge_rank=max(n['edge_rank'] for n in nodes),
                max_constraint_rank=max(n['constraint_rank'] for n in nodes),nodes=nodes)


def image(forms):
    columns=[];width=max((int(g).bit_length() for g in forms),default=0)
    for bit in range(width):columns.append(sum(((g>>bit)&1)<<j for j,g in enumerate(forms)))
    result=[0]
    for column in basis(columns):result += [value^column for value in result]
    return result


class CountTrellis:
    def __init__(self,keys,offsets=None,order=None,max_state_bits=10):
        self.keys=tuple(map(int,keys));self.n=len(self.keys)
        if not self.n or any(key<0 for key in self.keys):raise ValueError('Nonempty nonnegative character keys required')
        self.order=tuple(range(self.n)) if order is None else tuple(map(int,order))
        self.profile=rank_profile(self.keys,self.order);self.dimension=len(basis(self.keys))
        if self.profile.max()>max_state_bits:raise RuntimeError('Exact trellis state-bit cap exceeded before enumeration')
        offsets=np.zeros(self.n,dtype=int) if offsets is None else np.asarray(offsets)
        if offsets.shape!=(self.n,) or np.any((offsets!=0)&(offsets!=1)):raise ValueError('Binary affine offsets required')
        self.offsets=offsets.astype(int);ordered=[self.keys[i] for i in self.order]
        width=max(key.bit_length() for key in self.keys);self.boundaries=[]
        for j in range(self.n+1):self.boundaries.append(intersection(ordered[:j],ordered[j:],width))
        if any(len(h)!=r for h,r in zip(self.boundaries,self.profile)):raise AssertionError('Intersection dimension mismatch')
        self.edges=[]
        for j,coordinate in enumerate(self.order):
            previous=self.boundaries[j];following=self.boundaries[j+1];r=len(previous)
            transitions=defaultdict(list)
            for value in image(previous+(self.keys[coordinate],)+following):
                source=value&((1<<r)-1);symbol=((value>>r)&1)^int(self.offsets[coordinate]);target=value>>(r+1)
                transitions[source].append((target,symbol))
            degrees={len(edges) for edges in transitions.values()}
            if len(degrees)!=1 or not degrees.issubset({1,2}):raise AssertionError('Invalid binary trellis branching')
            self.edges.append({source:tuple(sorted(edges)) for source,edges in transitions.items()})

    def evaluate(self,y,amplitudes,count,variance,*,marked_bits=None,state_cap=100000,transition_cap=2000000):
        y=np.asarray(y,dtype=float);amplitudes=np.asarray(amplitudes,dtype=float)
        if y.shape!=(self.n,) or amplitudes.shape!=(self.n,) or not np.isfinite(y).all() or not np.isfinite(amplitudes).all():
            raise ValueError('Finite observation and amplitude vectors required')
        if not isinstance(count,int) or count<1 or variance<=0 or not math.isfinite(variance):raise ValueError('Positive count/noise required')
        marked=marked_bits is not None
        if marked:
            marked_bits=np.asarray(marked_bits)
            if marked_bits.shape!=(self.n,) or np.any((marked_bits!=0)&(marked_bits!=1)):raise ValueError('Binary marked word required')
        tick=time.perf_counter();frontier={((1 if marked else 0,count),):1.};logevidence=0.;profiles=[1];work=0;zero_emissions=0
        for j,coordinate in enumerate(self.order):
            normal=-.5*math.log(2*math.pi*variance)
            logs=np.array([normal-(y[coordinate]-amplitudes[coordinate]*(count-2*ones))**2/(2*variance) for ones in range(count+1)])
            shift=float(logs.max());likelihood=np.exp(logs-shift);following=defaultdict(float)
            zero_emissions+=int(np.count_nonzero(likelihood==0))
            for histogram,mass in frontier.items():
                partial={((),0):mass}
                for state,multiplicity in histogram:
                    source=state>>1 if marked else state;alive=bool(state&1) if marked else False
                    edges=self.edges[j][source]
                    if marked:edges=tuple(((target<<1)|int(alive and symbol==marked_bits[coordinate]),symbol) for target,symbol in edges)
                    allocations=[]
                    for first in (range(multiplicity+1) if len(edges)==2 else (multiplicity,)):
                        counts=(first,multiplicity-first) if len(edges)==2 else (multiplicity,)
                        probability=math.comb(multiplicity,first)*2.**(-multiplicity) if len(edges)==2 else 1.
                        targets=defaultdict(int);ones=0
                        for (target,symbol),number in zip(edges,counts):
                            if number:targets[target]+=number;ones+=symbol*number
                        allocations.append((tuple(sorted(targets.items())),ones,probability))
                    updated=defaultdict(float)
                    for (old,oldones),weight in partial.items():
                        for added,ones,probability in allocations:
                            work+=1
                            if work>transition_cap:raise RuntimeError('Exact count-trellis transition cap exceeded')
                            combined=dict(old)
                            for target,number in added:combined[target]=combined.get(target,0)+number
                            updated[(tuple(sorted(combined.items())),oldones+ones)]+=weight*probability
                    partial=updated
                for (histogram,ones),weight in partial.items():following[histogram]+=weight*likelihood[ones]
                if len(following)>state_cap:raise RuntimeError('Exact count-trellis frontier cap exceeded')
            total=math.fsum(following.values())
            if not total>0:raise FloatingPointError('Count trellis lost all mass numerically')
            frontier={key:value/total for key,value in following.items()};logevidence+=math.log(total)+shift
            profiles.append(len(frontier))
        count_posterior=np.zeros(count+1) if marked else None
        if marked:
            for histogram,mass in frontier.items():count_posterior[sum(m for state,m in histogram if state&1)]+=mass
        return dict(log_evidence=logevidence,count_posterior=None if count_posterior is None else count_posterior.tolist(),
                    frontier_sizes=profiles,allocation_entries=work,seconds=time.perf_counter()-tick,
                    source_dimension=self.dimension,max_state_bits=int(self.profile.max()),
                    zero_emission_values=zero_emissions,formal_numerical_certificate=False)


class PairMaxTrellis:
    """Exact maximum and path for two ordered copies, with arbitrary joint symbol potentials."""

    def __init__(self, keys, order=None, max_state_bits=5):
        started = time.perf_counter()
        self.single = CountTrellis(keys, order=order, max_state_bits=max_state_bits)
        self.n, self.edges = self.single.n, []
        for j, stage in enumerate(self.single.edges):
            entries = np.array([(s, t, z) for s, edges in stage.items() for t, z in edges], dtype=np.int32)
            previous, following = (1 << int(r) for r in self.single.profile[j:j+2])
            source = (entries[:, 0, None] * previous + entries[None, :, 0]).ravel()
            target = (entries[:, 1, None] * following + entries[None, :, 1]).ravel()
            symbol = (2 * entries[:, 2, None] + entries[None, :, 2]).ravel()
            self.edges.append((source, target, symbol, following * following))
        self.transition_count = sum(len(e[0]) for e in self.edges)
        self.stored_edge_bytes = sum(a.nbytes for e in self.edges for a in e[:3])
        self.setup_seconds = time.perf_counter() - started

    def maximize(self, potentials):
        potentials = np.asarray(potentials, dtype=float)
        if potentials.ndim != 3 or potentials.shape[1:] != (self.n, 4) or not len(potentials):
            raise ValueError('Require batch by coordinate by four ordered-symbol potentials')
        if np.isnan(potentials).any() or np.isposinf(potentials).any():
            raise ValueError('Only finite scores and impossible negative-infinity symbols are supported')
        started = time.perf_counter()
        batch = len(potentials); best = np.zeros((batch, 1)); backpointers = []
        for coordinate, (source, target, symbol, states) in zip(self.single.order, self.edges):
            scores = best[:, source] + potentials[:, coordinate, symbol]
            following = np.full((batch, states), -np.inf)
            indices = np.arange(batch)[:, None] * states + target
            np.maximum.at(following.ravel(), indices.ravel(), scores.ravel())
            chosen = np.full((batch, states), len(source), dtype=np.int32)
            keep = np.isfinite(scores) & (scores == following[:, target])
            edge_ids = np.broadcast_to(np.arange(len(source), dtype=np.int32), scores.shape)
            np.minimum.at(chosen.ravel(), indices[keep], edge_ids[keep])
            backpointers.append(chosen); best = following
        paths = np.full((batch, self.n), -1, dtype=np.int8)
        for row in np.flatnonzero(np.isfinite(best[:, 0])):
            state = 0
            for coordinate, edges, chosen in zip(reversed(self.single.order), reversed(self.edges), reversed(backpointers)):
                edge = chosen[row, state]
                paths[row, coordinate] = edges[2][edge]
                state = edges[0][edge]
            if state != 0:raise AssertionError('Pair path does not return to the initial trellis state')
        work = dict(transition_evaluations=batch * self.transition_count, backward_steps=int((paths[:, 0] >= 0).sum()) * self.n,
            stored_backpointer_entries=sum(a.size for a in backpointers), max_frontier_entries=batch * max(e[3] for e in self.edges))
        return dict(values=[float(v) if np.isfinite(v) else None for v in best[:, 0]], symbols=paths.tolist(),
            work=work, seconds=time.perf_counter() - started)


def coordinate_orders(n):
    width=n.bit_length()-1;coordinates=range(n);orders={}
    axes=list(range(width))
    for family,base in (('forward',axes),('reverse',axes[::-1])):
        for shift in range(width):
            permutation=base[shift:]+base[:shift]
            order=[sum(((i>>bit)&1)<<permutation[bit] for bit in range(width)) for i in coordinates]
            orders[f'{family}_{shift}']=order
    rng=np.random.default_rng(20261105)
    for j in range(8):orders[f'random_{j}']=rng.permutation(n).tolist()
    return orders


def panel(out):
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    paths=[Path(__file__),ROOT/'tests/polar_cell_trellis_test.py',ROOT/'baselines/polar.py',ROOT/'framework/polar_tractable.py',
           ROOT/'baselines/odma_polar.py']
    design=dict(scope='Exact common-pattern occupancy trellis plus CRC/polar boundary profiles; no full receiver.',
        fixtures=[(6,32,8),(14,32,0),(87,512,16),(103,512,0),(88,512,16),(104,512,0)],
        coordinate_orders='All cyclic axis orders and reversed cyclic orders, plus eight seed20261105 random permutations.',
        counts=[1,2,26,100],physical_bank_seed=6101,physical_cut=15000,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for p in paths:shutil.copy2(p,out/'sources'/p.name)
    profiles=[]
    for b,n,crc in design['fixtures']:
        code=PolarCode(b,n,crc);keys=[integer(row) for row in code.encode(np.eye(b,dtype=np.uint8)).T];orders=[]
        for name,order in coordinate_orders(n).items():
            tick=time.perf_counter();profile=rank_profile(keys,order);rank=int(profile.max())
            orders.append(dict(name=name,order=order,profile=profile.tolist(),max_rank=rank,first_max_cut=int(np.argmax(profile)),
                boundary_histogram_log10={str(k):log10_histograms(rank,k) for k in design['counts']},seconds=time.perf_counter()-tick))
        row=dict(payload_bits=b,code_length=n,crc_bits=crc,generator_sha256=hashlib.sha256(code.encode(np.eye(b,dtype=np.uint8)).tobytes()).hexdigest(),orders=orders)
        profiles.append(row);print(b,n,crc,'native',orders[0]['max_rank'],'best',min(o['max_rank'] for o in orders),flush=True)
    from baselines.odma_polar import ODMAPolarBaseline
    block=ODMAPolarBaseline(100,30000,design['physical_bank_seed'],prefix_bits=13,code_length=512,crc_bits=16,list_size=1)
    native=profiles[2]['orders'][0]['profile'];lengths=np.sum(block.positions<design['physical_cut'],axis=1)
    physical=dict(patterns=len(lengths),cut=design['physical_cut'],past_symbol_range=[int(lengths.min()),int(lengths.max())],
        boundary_rank_range=[min(native[j] for j in lengths),max(native[j] for j in lengths)],
        positions_sha256=hashlib.sha256(block.positions.tobytes()).hexdigest())
    code=PolarCode(3,4,0);keys=[integer(row) for row in code.encode(np.eye(3,dtype=np.uint8)).T]
    engine=CountTrellis(keys);small=[]
    for k in (2,10,100):
        value=engine.evaluate(np.array([.25,-.5,1.,-.25]),np.full(4,.5),k,.2,transition_cap=5000000)
        small.append(dict(count=k,**value));print('SPC control',k,value['frontier_sizes'],value['allocation_entries'],flush=True)
    result=dict(profiles=profiles,physical_cut=physical,low_width_controls=small)
    (out/'profiles.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'complete.json').write_text(json.dumps(dict(status='finished',fixtures=len(profiles),physical_cut=physical))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();panel(args.out)
