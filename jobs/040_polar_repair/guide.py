"""Observation-guided, equivalent polar stage order for a residual query."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from baselines.polar import PolarCode, append_crc, polar_transform
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry, make_frame

HIST = ROOT/'results/polar_dec35_exploration_2026-11-11'
NAMES = ('base128','base256','guided','uniform','all_orders','wide4096')


def rotations(code, width):
    d = code.n.bit_length()-1
    index = np.arange(code.n)
    plans = []
    for shift in range(d):
        rotated = ((index<<shift) | (index>>(d-shift))) & (code.n-1)
        inverse = np.argsort(rotated)
        info = rotated[code.information]
        provider = PolarCode(code.k,code.n,0,width)
        provider.information = np.sort(info)
        provider.frozen = code.frozen[inverse].copy()
        recover = np.searchsorted(provider.information,info)
        plans.append((inverse,provider,recover))
    return plans


def decode(plan,llr,crc):
    inverse,provider,recover = plan
    leaf,metrics = provider.decode_list(llr[inverse])
    data = leaf[:,recover]
    payload = data[:,:data.shape[1]-crc]
    ok = np.all(append_crc(payload,crc)==data,axis=1)
    return payload[ok],metrics[ok]


def erasures(e):
    size = len(e)
    while size>1:
        a,b = np.split(e.reshape(-1,size),2,axis=1)
        joint = a*b
        e = np.concatenate((a+b-joint,joint),axis=1).ravel()
        size //= 2
    return e


def select(plans, llr, uniform):
    e = 2*expit(-np.abs(llr))
    if uniform:
        e[:] = e.mean()
    scores = [float(erasures(e[inv])[p.information].sum()) for inv,p,_ in plans[1:]]
    return 1+int(np.argmin(scores)), scores


def finite():
    rng = np.random.default_rng(449002)
    n = 8
    code = PolarCode(2,n,4,64)
    bits = ((np.arange(2**n)[:,None] >> np.arange(n-1,-1,-1)) & 1).astype(np.uint8)
    x = polar_transform(bits)
    payload = bits[:4,-2:]
    words = code.encode(payload)
    checked = 0
    for _ in range(6):
        llr = rng.normal(size=n)
        rank = np.argsort(words @ llr,kind='stable')
        expected = np.logaddexp(0,(2*words.astype(float)-1)*llr).sum(axis=1)
        for plan in rotations(code,64):
            assert np.array_equal(polar_transform(bits[:,plan[0]]),x[:,plan[0]])
            out,metric = decode(plan,llr,4)
            np.testing.assert_equal(out,payload[rank]); np.testing.assert_allclose(metric,expected[rank],atol=1e-12)
            checked += 1
        e = rng.uniform(.05,.95,n)
        result = np.zeros(n)
        for erased in bits.astype(bool):
            feasible = bits[np.all(x[:,~erased]==0,axis=1)]
            weights = np.prod(np.where(erased,e,1-e))
            for t in range(n):
                result[t] += weights * np.any(feasible[:,t])
                feasible = feasible[feasible[:,t]==0]
        np.testing.assert_allclose(erasures(e),result,atol=1e-12)
    return dict(transport_exhaustive_cases=checked,nonuniform_erasure_probabilities=48,erasure_masks=6*256)


def score(labels, counts):
    truth = Counter(labels)
    return dict(misses=(truth-Counter(counts)).total(),false=(Counter(counts)-truth).total())


def one(seed):
    oldfile = HIST/'count_growth/main'/f'frame_{seed}.json'
    widefile = HIST/'algebra/folded_terminal/main'/f'frame_{seed}.json'
    saved,wide = (json.loads(p.read_bytes()) for p in (oldfile,widefile))
    old = saved['arms']['count_growth']
    fitted,ids = Counter(dict(old['cancellation_action'])),old['bank']
    baseline,labels = Counter(dict(old['action'])),saved['labels']
    result = dict(seed=seed,reference=score(labels,baseline),eligible=fitted.total()==99,
                  source=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (oldfile,widefile)])
    assert result['eligible']==wide['eligible'] and old['meta']['complete']
    if not result['eligible']:
        return result
    t0=perf_counter()
    model,_ = geometry(seed)
    s,truth = make_frame(model,seed,0)
    assert truth==labels and input_snapshot(s)==saved['input_snapshot']
    result['geometry_source_check_seconds']=perf_counter()-t0
    t0=perf_counter()
    bank=CountBank(s,ids)
    raw=s.y-bank.matrix@bank.vector(fitted)
    p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
    assert p==wide['arms']['magnitude']['trace']['pattern']
    llr,_=cavity_query(s,fitted,raw,p)
    result.update(pattern=p,rank_input_seconds=perf_counter()-t0,llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest())
    t0=perf_counter()
    plans=rotations(model.code,128)
    result['plan_seconds']=perf_counter()-t0
    selected, seconds, scores = {},{},{}

    for key in ('guided','uniform'):
        t0=perf_counter()
        selected[key],scores[key]=select(plans,llr,key=='uniform')
        seconds[key]=perf_counter()-t0
    candidates,times = {},{}
    for i in np.roll(np.arange(9),seed%9):
        t0=perf_counter()
        payload,metrics = decode(plans[i],llr,16)
        words=[model.word(p,b) for b in payload]
        times[int(i)]=perf_counter()-t0
        candidates[int(i)] = words
        if not len(payload):
            assert not len(metrics)
            continue
        direct = np.logaddexp(0,(2*model.code.encode(payload).astype(float)-1)*llr).sum(axis=1)
        np.testing.assert_allclose(direct,metrics,atol=1e-9)
    for width in (128,256,4096):
        t0=perf_counter()
        payload,_=PolarCode(87,512,16,width).decode_list(llr)
        words=[model.word(p,b) for b in payload]
        times[width]=perf_counter()-t0; candidates[width]=words
    assert candidates[0]==candidates[128] and candidates[4096]==wide['arms']['magnitude']['trace']['query_ids']
    outputs={}; collections={'base128':candidates[128],'base256':candidates[256],'wide4096':candidates[4096],
        'all_orders':sorted(set().union(*(candidates[i] for i in range(9))))}
    for key,i in selected.items():
        collections[key]=sorted(set(candidates[128]+candidates[i]))
    for key,query in collections.items():
        t0=perf_counter()
        bank=CountBank(s,ids)
        fresh,_=bank.extend(query)
        counts,fit=bank.refit(fitted) if fresh else (fitted,None)
        assert fit is None or fit['converged']
        counts,_=support_completion(s,counts,bank.words)
        outputs[key]=dict(**score(labels,counts),action=sorted(counts.items()),fresh=fresh,query=query,refit_readout_seconds=perf_counter()-t0)
    assert outputs['wide4096']['action']==[tuple(v) for v in wide['arms']['magnitude']['action']]
    result.update(selected=selected,scores=scores,selection_seconds=seconds,scl_seconds=times,
                  outputs=outputs,per_order_ids={i:candidates[i] for i in range(9)},
                  missing_truth=sorted(set(labels)-set(ids)),labels=labels)
    return result


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    design=Path(__file__).with_name('guide_design.md')
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta=dict(finite=finite(),design=digest(design),source=digest(Path(__file__)),seeds=[7101,7228])
    (out/'freeze.json').write_text(json.dumps(meta,indent=2))
    rows=[]
    for seed in range(7101,7229):
        row=one(seed)
        rows.append(row)
        (out/f'frame_{seed}.json').write_text(json.dumps(row,separators=(',',':'),allow_nan=False))
    elig=[r for r in rows if r['eligible']]
    outsum={}
    for key in NAMES:
        m=sum(r['outputs'][key]['misses'] if r['eligible'] else r['reference']['misses'] for r in rows)
        f=sum(r['outputs'][key]['false'] if r['eligible'] else r['reference']['false'] for r in rows)
        saves=[r['outputs']['base256']['misses']-r['outputs'][key]['misses'] for r in elig]
        vswide=sum(r['outputs'][key]['action']!=r['outputs']['wide4096']['action'] for r in elig)
        def work(r):
            if key in ('guided','uniform'):
                return r['scl_seconds'][128]+r['scl_seconds'][r['selected'][key]]+r['selection_seconds'][key]+r['plan_seconds']
            if key=='all_orders':
                return sum(r['scl_seconds'][i] for i in range(9))+r['plan_seconds']
            return r['scl_seconds'][{'base128':128,'base256':256,'wide4096':4096}[key]]
        outsum[key]=dict(misses=m,false=f,wins256=sum(v>0 for v in saves),losses256=sum(v<0 for v in saves),
            different_from_wide=vswide,setup_select_search_seconds=sum(work(r) for r in elig),
            refit_readout_seconds=sum(r['outputs'][key]['refit_readout_seconds'] for r in elig))
    diff=[r['outputs']['uniform']['misses']-r['outputs']['guided']['misses'] for r in elig]
    guided=outsum['guided']; wide=outsum['wide4096']
    summary=dict(arms=outsum,frames=len(rows),eligible=len(elig),compared_only_to_archive=True,
        selected={mode:dict(Counter(r['selected'][mode] for r in elig)) for mode in ('guided','uniform')},
        different_selectors=sum(r['selected']['guided']!=r['selected']['uniform'] for r in elig),guided_vs_uniform_net=sum(diff),
        guided_vs_uniform_wins=sum(x>0 for x in diff),accuracy_gate=outsum['base256']['misses']-guided['misses']>=2 and guided['wins256']>=2,
        cost_gate=guided['different_from_wide']==0 and guided['setup_select_search_seconds']<=.5*wide['setup_select_search_seconds'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.out:
        main(args.out)
    else:
        print(finite())
