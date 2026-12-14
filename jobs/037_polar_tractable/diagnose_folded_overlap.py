"""Relative-sign image and syndrome cost of the full folded channel at specified patterns."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, bits, independent
from rollback_frames import geometry

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11/algebra/folded_terminal'


def relative_rows(model, patterns):
    """Rows of the joint linear map, grouped in the physical order of their observations."""
    if not len(patterns):
        return [], [], []
    pos = model.positions[patterns].ravel()
    order = np.argsort(pos, kind='stable')
    resources, first, degrees = np.unique(pos[order], return_index=True, return_counts=True)
    collisions = degrees > 1
    groups, rows = [], []
    # Private chips retain their individual folded factors but require no sign variable.
    for j, start, degree in zip(resources[collisions], first[collisions], degrees[collisions], strict=True):
        slots, coords = np.divmod(order[start:start+degree], model.code.n)
        forms = [model.keys[i] << (int(u)*model.b) for u,i in zip(slots,coords,strict=True)]
        groups.append((int(j), slots, coords, len(rows)))
        rows.extend(forms[0]^form for form in forms[1:])
    return groups, rows, order[first[~collisions]]


def parity_checks(rows):
    pivots, dependencies = {}, []
    for index, row in enumerate(rows):
        tag = 1 << index
        while row:
            bit = row.bit_length()-1
            if bit not in pivots:
                pivots[bit] = (row, tag)
                break
            value, other = pivots[bit]
            row, tag = row^value, tag^other
        if row == 0:
            dependencies.append(tag)
    return len(pivots), dependencies


def log_folded_ratio(r, shift, variance):
    f = shift*r/variance
    return np.logaddexp(f,-f) - np.log(2.) - shift**2/(2*variance)


def exact_score(model, patterns, raw, variance):
    groups, rows, private = relative_rows(model, patterns)
    rank, checks = parity_checks(rows)
    if len(checks) > 16:
        raise ValueError('Declared finite syndrome workspace exceeded')
    states = np.arange(1 << len(checks))
    dp = np.full(len(states), -np.inf)
    dp[0] = 0.
    if len(private):
        slots, coords = np.divmod(private, model.code.n)
        p = patterns[slots]
        dp[0] = log_folded_ratio(raw[model.positions[p,coords]], model.amplitudes[p,coords], variance).sum()
    for j, slots, coords, offset in groups:
        width = len(slots)-1
        amplitudes = model.amplitudes[patterns[slots],coords]
        cols = [sum(((check >> (offset+i)) & 1) << d for d,check in enumerate(checks)) for i in range(width)]
        next_dp = np.full(len(states), -np.inf)
        for choice in range(1 << width):
            value, shift = amplitudes[0], 0
            for i in range(width):
                bit = (choice >> i) & 1
                shift ^= cols[i] if bit else 0
                value += (1-2*bit)*amplitudes[i+1]
            term = log_folded_ratio(raw[j], value, variance) - width*np.log(2.)
            next_dp = np.logaddexp(next_dp, dp[states^shift]+term)
        dp = next_dp
    return float(dp[0]+len(checks)*np.log(2.)), rank, len(checks)


def small():
    model = PolarModel(PolarCode(3,8,4), np.arange(8)+np.array([[0],[2],[7],[12]]),
                       np.sqrt((1+np.roll(np.arange(8)[None,:], 0, axis=1))/36)*np.ones((4,1)),20)
    source = np.stack([bits(i,model.b) for i in range(1 << model.b)])
    code = model.code.encode(source)
    tested, terms, error = [], 0, 0.
    for indices in [[], [0], [2], [0,2], [0,3], [0,1], [1,1], [0,1,2], [0,0,1], [3,3,3]]:
        patterns = np.array(indices, dtype=int)
        wave = np.zeros((1,model.n))
        for p in patterns:
            local = np.zeros((len(code),model.n))
            local[:,model.positions[p]] = (1.-2.*code)*model.amplitudes[p]
            wave = (wave[:,None]+local[None]).reshape(-1,model.n)
        groups, rows, _ = relative_rows(model, patterns)
        # Enumerate joint image cardinality without using row elimination.
        image = {sum(((word&key).bit_count()%2) << j for j,key in enumerate(rows)) for word in range(1 << (model.b*len(indices)))}
        for raw in (np.zeros(model.n), np.cos(np.arange(model.n)/3.), 4.*np.sin(np.arange(model.n))):
            for var in (.07,.33):
                actual, rank, nullity = exact_score(model,patterns,raw,var)
                assert 1 << rank == len(image) and rank+nullity == len(rows)
                base = -.5*np.log(2*np.pi*var)
                folded = np.logaddexp(base-(raw-wave)**2/(2*var),base-(-raw-wave)**2/(2*var)).sum(axis=1)
                pure = np.sum(base-raw**2/(2*var)+np.log(2.))
                wanted = float(logsumexp(folded) - np.log(len(wave)) - pure)
                error = max(error, abs(actual-wanted))
                assert abs(actual-wanted) < 2e-10, (indices,var,actual,wanted)
                terms += len(wave)
        tested.append(dict(patterns=indices, relative_bits=len(rows), rank=rank, checks=nullity,
                            collision_degrees=[len(slots) for _,slots,_,_ in groups]))
    return dict(passed=True, cases=6*len(tested), full_tuple_likelihood_terms=terms, maximum_log_error=error, geometries=tested)


def dimensions(model, patterns):
    pos = model.positions[patterns].ravel()
    _,deg = np.unique(pos,return_counts=True)
    d = int(len(pos)-len(deg))
    lower = max(0,d-model.b*len(patterns))
    local = sum(1 << (int(k)-1) for k in deg if k>1)
    if lower > 16:
        rank = nullity = None
        passed = False
    else:
        _, rows, _ = relative_rows(model, patterns)
        assert len(rows)==d
        pivots = {}
        for key in rows:
            independent(key,pivots)
        rank = len(pivots)
        nullity = d-rank
        passed = nullity<=4 and (1 << nullity)*local<=1_000_000
    return dict(D=d, rank=rank, nullity=nullity, nullity_lower=lower, max_degree=int(max(deg)),
        collision_factor_states=local, private=int(np.count_nonzero(deg==1)), repeated=len(patterns)-len(set(patterns)),
        meets_cost_gate=passed)


def bytesum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(mode,out):
    if out.exists():
        raise FileExistsError(out)
    sources = [Path(__file__), BASE/'overlap_design.json', ROOT/'baselines/polar.py', ROOT/'framework/polar_tractable.py',
               ROOT/'jobs/037_polar_tractable/rollback_frames.py', ROOT/'benchmarks/polar_energy_geometry.py',
               ROOT/'baselines/odma_polar.py']
    bindings = {str(p.relative_to(ROOT)):bytesum(p) for p in sources}
    tick = time.perf_counter()
    if mode=='finite':
        result = small()
    else:
        prior = BASE/'overlap_finite.json'
        exact = json.loads(prior.read_bytes())
        assert exact['passed'] and exact['bindings']==bindings
        rows,diagonal,costs = [], [], {}
        for seed in range(7001,7005):
            t = time.perf_counter()
            model, _ = geometry(seed)
            costs[seed] = time.perf_counter()-t
            for h in (2,4,8,12,20,100):
                for i in range(16):
                    p = np.random.default_rng([231118,seed,h,i]).integers(model.p,size=h)
                    rows.append(dict(seed=seed,h=h,draw=i,patterns=p.tolist(),**dimensions(model,p)))
            diagonal.append(dict(seed=seed,**dimensions(model,np.zeros(2,dtype=int))))
        gates = {h:[sum(r['meets_cost_gate'] for r in rows if r['seed']==s and r['h']==h) for s in range(7001,7005)]
                 for h in (2,4,8,12,20,100)}
        result = dict(rows=rows, diagonal=diagonal, counts_meeting_gate=gates, all_bank_gates={h:min(v)>=15 for h,v in gates.items()},
            geometry_seconds=costs, finite_sha256=bytesum(prior), scope='Geometry-only conditional multiset costs. No received data or unknown-pattern discovery.')
    assert bindings=={str(p.relative_to(ROOT)):bytesum(p) for p in sources}
    result.update(bindings=bindings, seconds=time.perf_counter()-tick)
    with out.open('x') as stream:
        json.dump(result,stream,indent=2)
    print({k:v for k,v in result.items() if k not in ('bindings','rows','geometries')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('finite','geometry'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.mode,args.out)
