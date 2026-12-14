"""CRC neighbors of completed inner polar lists at a DEC-35 terminal query."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from baselines.polar import PolarCode, append_crc
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import integer
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry, make_frame

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11'
SEEDS = range(7101,7229)
ARMS = ('base','narrow','fixed','repair','wide','wide_repair')


def syndrome(data, b, crc):
    bits = append_crc(data[:,:b],crc)[:,b:] ^ data[:,b:]
    return bits.astype(np.uint32) @ (1<<np.arange(crc-1,-1,-1,dtype=np.uint32))


def index(b, crc):
    n = b+crc
    cols = np.r_[syndrome(np.eye(n,dtype=np.uint8),b,crc),np.uint32(0)]
    flips = np.asarray([e+(n,)*(3-w) for w in range(4) for e in itertools.combinations(range(n),w)],dtype=np.int16)
    keys = np.bitwise_xor.reduce(cols[flips],axis=1)
    order = np.argsort(keys,kind='stable')
    offsets = np.searchsorted(keys[order],np.arange((1<<crc)+1,dtype=np.uint32))
    return flips[order],offsets


def neighbors(paths,b,crc,table):
    flips,idx = table
    sels,err = [],[]
    for i,key in enumerate(syndrome(paths,b,crc)):
        if key:  # Native CRC-valid leaves already enter every arm.
            lo,hi = idx[key:key+2]
            if hi>lo:
                sels.extend([i]*(hi-lo))
                err.append(flips[lo:hi])
    if not sels:
        return np.empty((0,b),dtype=np.uint8),0
    errors = np.concatenate(err)
    data = np.pad(paths[sels],[(0,0),(0,1)])
    for j in range(3):
        data[np.arange(len(data)),errors[:,j]] ^= 1
    legal = data[:,:-1]
    if np.any(syndrome(legal,b,crc)):
        raise ValueError('Failed CRC syndrome cancellation')
    return np.unique(legal[:,:b],axis=0),len(legal)


def rank(code, paths, llr, penalty):
    if len(paths)==0:
        return [],None
    signs = 1.-2.*code.encode(paths)
    odds = np.einsum('ij,j->i',signs,llr)*.5-penalty
    best = int(np.argmax(odds))
    return ([paths[best]] if odds[best]>0 else []),float(odds[best])


def finite():
    b,crc = 4,8
    model = PolarCode(b,16,crc,8)
    words = np.array(list(itertools.product((0,1),repeat=b)),dtype=np.uint8)
    legal = append_crc(words,crc)
    table = index(b,crc)
    tests = 0
    for raw in itertools.product((0,1),repeat=b+crc):
        d = np.array(raw,dtype=np.uint8)
        if np.any(np.all(legal==d,axis=1)):
            continue
        got,n = neighbors(d[None],b,crc,table)
        want = words[np.sum(d!=legal,axis=1)<=3]
        assert np.array_equal(got,want) and n==len(want)
        tests+=1
    rng = np.random.default_rng(3869)
    sig = 1.-2.*model.encode(words)
    for _ in range(16):
        amp = rng.uniform(.1,.75,16)
        y = rng.normal(size=16)
        var = rng.uniform(.03,.2)
        llr = 2*amp*y/var
        penalty = amp@amp/(2*var) + 6*np.log(2.)
        top,score = rank(model,words,llr,penalty)
        direct = (y@y-((y-sig*amp)**2).sum(axis=1))/(2*var)-6*np.log(2.)
        np.testing.assert_allclose(direct.max(),score,atol=1e-10)
        assert (score<=0 and not top) or np.array_equal(top[0],words[np.argmax(direct)])
    return dict(exhaustive_syndromes=tests,physical_rank=16)


def metrics(action,truth):
    return dict(misses=(truth-action).total(),false=(action-truth).total())


def one(seed,table):
    prev = json.loads((BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
    audit = json.loads((BASE/'algebra/folded_terminal/main'/f'frame_{seed}.json').read_bytes())
    old = prev['arms']['count_growth']
    bank = set(old['bank'])
    fit,action = (Counter(dict(old[k])) for k in ('cancellation_action','action'))
    truth = Counter(prev['labels'])
    row = dict(seed=seed,eligible=100-fit.total()==1,baseline=metrics(action,truth))
    assert row['eligible']==audit['eligible'] and old['meta']['complete']
    if not row['eligible']:
        return row
    setup=time.perf_counter()
    model,_=geometry(seed)
    s,labels=make_frame(model,seed,0)
    assert labels==prev['labels'] and input_snapshot(s)==prev['input_snapshot']
    shared=CountBank(s,bank)
    raw=s.y-shared.matrix@shared.vector(fit)
    p=int(np.argmax(np.abs(raw[model.positions]).sum(axis=1)))
    target=audit['arms']['magnitude']
    assert p==target['trace']['pattern']
    llr,_=cavity_query(s,fit,raw,p)
    times={'geometry_and_shared_verification':time.perf_counter()-setup}
    tic=time.perf_counter()
    rawcode=PolarCode(103,512,0,128)
    assert np.array_equal(rawcode.information,model.code.information)
    paths,_=rawcode.decode_list(llr)
    legal=syndrome(paths,87,16)==0
    narrow=[model.word(p,v[:87]) for v in paths[legal]]
    times['raw128']=time.perf_counter()-tic
    audit_narrow,_=model.code.decode_list(llr)
    assert narrow==[model.word(p,v) for v in audit_narrow]
    penalty=model.amplitudes[p]@model.amplitudes[p]/(2*s.noise_var)+model.B*np.log(2.)
    tic=time.perf_counter()
    fixed=np.unique(paths[:,:87],axis=0)
    topfixed,fs=rank(model.code,fixed,llr,penalty)
    fixids=[model.word(p,v) for v in topfixed]
    times['fixed']=time.perf_counter()-tic
    tic=time.perf_counter()
    near,joined=neighbors(paths,87,16,table)
    top,score=rank(model.code,near,llr,penalty)
    repaired=[model.word(p,v) for v in top]
    times['repair']=time.perf_counter()-tic
    tic=time.perf_counter()
    widecode=PolarCode(87,512,16,4096)
    wide,_=widecode.decode_list(llr)
    wide=[model.word(p,v) for v in wide]
    times['wide']=time.perf_counter()-tic
    assert wide==target['trace']['query_ids']
    sets=dict(narrow=narrow, fixed=narrow+fixids, repair=narrow+repaired,wide=wide,wide_repair=wide+repaired)
    row['arms']={}
    for mode,ids in sets.items():
        tic=time.perf_counter()
        work=CountBank(s,bank)
        new,_=work.extend(ids)
        counts,meta=work.refit(fit) if new else (fit,None)
        assert not meta or meta['converged']
        out,_=support_completion(s,counts,work.words)
        times[mode+'_post']=time.perf_counter()-tic
        row['arms'][mode]=dict(ids=ids,new_true=sorted(set(new)&truth.keys()),new_false=len(set(new)-truth.keys()),
             action=sorted(out.items()),**metrics(out,truth))
        if mode=='wide':
            assert out==Counter(dict(target['action']))
    ceiling={name:set(model.word(p,w) for w in bits) for name,bits in [('radius',near),('fixed',fixed)]}
    missing={w for w in truth if w not in bank and w>>87==p}
    distances={}
    for w in missing:
        payload=np.array([int(bit) for bit in format(w%(1<<87),'087b')],np.uint8)[None]
        true=append_crc(payload,16)
        distances[str(w)]=int((paths!=true).sum(axis=1).min())
    assert {int(w) for w,d in distances.items() if d in (1,2,3)}<=ceiling['radius']|set(narrow)
    row.update(pattern=p,times=times,paths=len(paths),crc_valid=int(legal.sum()),joined=joined,unique=len(near),
               fixed_unique=len(fixed),radius_top=score,fixed_top=fs,missing=sorted(missing),distance=distances,
               oracle={k:sorted(v&missing) for k,v in ceiling.items()})
    return row


def summarize(rows,build):
    totals={k:Counter() for k in ARMS}
    better=Counter()
    times=Counter()
    for r in rows:
        for arm in ARMS:
            o=r['baseline'] if arm=='base' or not r['eligible'] else r['arms'][arm]
            totals[arm].update({k:o[k] for k in ('misses','false')})
        if r['eligible']:
            a=r['arms']
            for n,m in [('wide','wide_repair'),('narrow','repair')]:
                better[n+'_wins']+=int(a[n]['misses']>a[m]['misses'])
                better[n+'_maxgain']=max(better[n+'_maxgain'],a[n]['misses']-a[m]['misses'])
            times.update(r['times'])
    count=[r for r in rows if r['eligible']]
    saved=totals['wide']['misses']-totals['wide_repair']['misses']
    narrow_saved=totals['narrow']['misses']-totals['repair']['misses']
    cheaper=(times['raw128']+times['repair']+build)<=.75*times['wide']
    beyond=sum(len(set(r['arms']['repair']['new_true'])-set(r['arms']['fixed']['new_true'])) for r in count)
    gain_gate= saved>=2 and better['wide_wins']>=2 and saved>better['wide_maxgain'] and totals['wide_repair']['false']-totals['wide']['false']<=saved
    sub_gate= (totals['repair']['misses']<=totals['wide']['misses'] and totals['repair']['false']<=totals['wide']['false']
               and narrow_saved>=2 and better['narrow_wins']>=2 and cheaper)
    return dict(frames=len(rows),eligible=len(count),totals=totals,paired=better,
        oracle={k:sum(len(r['oracle'][k]) for r in count) for k in ('radius','fixed')},
        min_distance=dict(sorted(Counter(d for r in count for d in r['distance'].values()).items())),
        radius_oracle_beyond_128=sum(len(set(r['oracle']['radius'])-set(r['arms']['narrow']['new_true'])) for r in count),
        radius_oracle_beyond_wide=sum(len(set(r['oracle']['radius'])-set(r['arms']['wide']['new_true'])) for r in count),
        acquired_true_beyond_fixed=beyond,joined=sum(r['joined'] for r in count),unique=sum(r['unique'] for r in count),
        selected_false={k:sum(r['arms'][k]['new_false'] for r in count) for k in ARMS if k!='base'},
        times=times,build_seconds=build,gain_gate=bool(gain_gate and beyond),substitution_gate=bool(sub_gate and beyond))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    checks=finite()
    if not args.out:
        print(checks)
        return
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    t=index(87,16)
    build=time.perf_counter()-start
    inputs={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ('legal_repair.py','legal_design.md')}
    (out/'freeze.json').write_text(json.dumps(dict(checks=checks,sources=inputs,seeds=[SEEDS.start,SEEDS.stop-1],
                           table_bytes=sum(a.nbytes for a in t),table_rows=len(t[0]),build_seconds=build),indent=2))
    rows=[]
    for seed in SEEDS:
        r=one(seed,t)
        (out/f'frame_{seed}.json').write_text(json.dumps(r,allow_nan=False))
        rows.append(r)
        if r['eligible']:
            print('Verified terminal frame',seed,flush=True)
    result=summarize(rows,build)
    (out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print(json.dumps(result))

if __name__=='__main__':
    main()
