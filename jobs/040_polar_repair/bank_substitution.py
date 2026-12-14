"""Source-labelled opportunity ceiling for local substitutions of a fitted legal SCL word."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'jobs/037_polar_tractable')]
from baselines.polar import PolarCode, append_crc
from framework.polar_tractable import bits, integer, independent
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry, make_frame

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11'
SEEDS = range(7101,7229)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def columns(code):
    h = code.crc_bits
    crc = append_crc(np.eye(code.payload_bits,dtype=np.uint8),h)[:,-h:]
    return [integer(row) for row in crc] + [1<<i for i in reversed(range(h))]


def low_weight(cols):
    # Each mask is a 103-bit stream in the same MSB-first convention as the polar encoder.
    singles, pairs = defaultdict(list), defaultdict(list)
    for i,col in enumerate(cols):
        singles[col].append(1 << (len(cols)-1-i))
    for i,j in combinations(range(len(cols)),2):
        pairs[cols[i]^cols[j]].append((1 << (len(cols)-1-i)) | (1 << (len(cols)-1-j)))
    result = set(singles[0]+pairs[0])
    for value, pair_masks in pairs.items():
        for x,y in combinations(pair_masks,2):
            if not x&y:
                result.add(x|y)
        for x in pair_masks:
            for y in singles.get(value,()):
                if not x&y:
                    result.add(x|y)
    return result


def nodes(code,cols,width):
    masks,dims = [],[]
    for start in range(0,code.n,width):
        ix = np.flatnonzero((code.information>=start)&(code.information<start+width))
        pivots = {}
        for j in ix:
            independent(cols[j],pivots)
        masks.append(sum(1 << (len(cols)-1-int(j)) for j in ix))
        dims.append(len(ix)-len(pivots))
    return masks,dims


def score_change(r,old,new,mask):
    delta = new-old
    np.testing.assert_array_equal(delta,np.where(mask,-2*old,0.))
    predicted = -2*((r[mask]+old[mask]) @ old[mask])
    actual = .5*(r@r-(r-delta)@(r-delta))
    np.testing.assert_allclose(predicted,actual,atol=1e-10,rtol=1e-11)
    return abs(float(actual-predicted))


def finite():
    rng = np.random.default_rng(400101)
    fixtures = []
    for b,h,size,width in ((8,4,16,8),(8,8,16,8),(10,8,32,16)):
        code=PolarCode(b,size,h)
        src=np.array([bits(x,b) for x in range(1<<b)])
        legal={integer(row) for row in append_crc(src,h)}
        cols=columns(code)
        shell=low_weight(cols)
        assert shell=={x for x in legal if 1<=x.bit_count()<=4}
        masks,dims = nodes(code,cols,width)
        assert [sum(x&~m==0 for x in legal) for m in masks] == [1<<dim for dim in dims]
        a=rng.uniform(.005,1.,size)
        for _ in range(16):
            old,d=rng.integers(len(src),size=2)
            old,new = a*(1.-2*code.encode(src[old])),a*(1.-2*code.encode(src[old^d]))
            score_change(rng.normal(size=size),old,new,code.encode(src[d]).astype(bool))
        fixtures.append(dict(payload=b,crc=h,size=size,legal=len(legal),shell=len(shell),dims=dims))
    return fixtures


def run(out):
    checks=finite()
    code=PolarCode(87,512,16)
    start=time.perf_counter()
    cols=columns(code)
    shell=low_weight(cols)
    masks,dims=nodes(code,cols,32)
    build=time.perf_counter()-start
    assert all(x==integer(append_crc(bits(x>>16,87),16)) for x in shell)
    batch=np.stack([bits(x>>16,87) for x in sorted(shell)])
    weights=code.encode(batch).sum(axis=1).astype(int)
    base_dir=BASE/'count_growth/main'
    term_dir=BASE/'algebra/folded_terminal/main'
    totals,rows,files=Counter(),[],{}
    phys=[]
    for seed in SEEDS:
        base,term=(direct/f'frame_{seed}.json' for direct in (base_dir,term_dir))
        files[str(seed)]=[digest(base),digest(term)]
        s,t=(json.loads(p.read_bytes()) for p in (base,term))
        arm=s['arms']['count_growth']
        fit=Counter(dict(arm['cancellation_action']))
        assert s['seed']==t['seed']==seed and arm['meta']['complete'] and t['eligible']==(fit.total()==99)
        if fit.total()!=99:
            continue
        phys.append(seed)
        truth=Counter(s['labels'])
        missing=truth-fit
        excess=fit-truth
        mag=t['arms']['magnitude']
        bank=set(arm['bank']).union(mag['trace']['query_ids'])
        action=Counter(dict(mag['action']))
        counts=Counter(eligible=1,wrong_state=int(bool(excess)),excess_copies=excess.total(),missing_copies=missing.total())
        pairs=[]
        for w,n in missing.items():
            seen=set()
            for anchor in fit:
                if anchor>>87!=w>>87 or w==anchor:
                    continue
                delta=integer(append_crc(bits(w^anchor,87),16))
                radius = delta in shell
                local = any(delta&~m==0 for m in masks)
                assert radius==(delta.bit_count()<=4)
                seen.add('any_anchor')
                if radius: seen.add('any_radius')
                if local: seen.add('any_node')
                if anchor in excess:
                    seen.add('excess_anchor')
                    if radius: seen.add('excess_radius')
                    if local: seen.add('excess_node')
                pairs.append(dict(anchor=anchor,target=w,excess=anchor in excess,stream_weight=delta.bit_count(),
                                  polar_nodes=[i for i,m in enumerate(masks) if m&delta],outside_bank=w not in bank))
            for name in seen:
                counts[name]+=n
                counts[name+'_outside']+=n*int(w not in bank)
                counts[name+'_still_missing']+=min(n,max(truth[w]-action[w],0))
        totals.update(counts)
        rows.append(dict(seed=seed,counts=counts,pairs=pairs))
    for seed in (phys[0],phys[-1]):
        data=json.loads((base_dir/f'frame_{seed}.json').read_bytes())
        model,_=geometry(seed)
        scenario,labels=make_frame(model,seed,0)
        assert data['input_snapshot']==input_snapshot(scenario) and data['labels']==labels
        fit=dict(data['arms']['count_growth']['cancellation_action'])
        residual=scenario.y.copy()
        for w,c in sorted(fit.items()):
            p,v=model.symbols(w)
            residual[model.positions[p]]-=c*v
        err=0.
        for w in sorted(fit)[:3]:
            p,old=model.symbols(w)
            for d in sorted(shell)[:6]:
                q,new=model.symbols(w^(d>>16))
                assert q==p
                err=max(err,score_change(residual[model.positions[p]],old,new,code.encode(bits(d>>16,87)).astype(bool)))
        next(r for r in rows if r['seed']==seed)['physical_max_score_error']=err
    positive={choice:[row['seed'] for row in rows if row['counts'][choice+'_outside']>0]
              for choice in ('excess_radius','excess_node')}
    summary=dict(frames=len(SEEDS),finite=checks,code_construction_seconds=build,
                 stream_weight_counts=dict(Counter(x.bit_count() for x in shell)),polar_weight_counts=dict(Counter(map(int,weights))),
                 node_nullities=dims,node_union_nonzero=sum((1<<dim)-1 for dim in dims),totals=totals,eligible=rows,
                 gate_frames=positive,advance={k:len(v)>=2 for k,v in positive.items()},frame_source_hashes=files,
                 physical_checks=[phys[0],phys[-1]],design_sha256=digest(Path(__file__).with_name('bank_design.md')),
                 driver_sha256=digest(Path(__file__)))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f: json.dump(summary,f,indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('eligible','frame_source_hashes')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
