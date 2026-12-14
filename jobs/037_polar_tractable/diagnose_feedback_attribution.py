"""Replay the frozen sequence of additional DEC-35 queries with numerator and variance crossed."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash
from framework.polar_count_feedback import PayloadMemo
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import PolarModel, PolarScenario
from diagnose_full_pattern import digest, write_json
from diagnose_native_rate_zero import input_snapshot
from rollback_frames import geometry, make_frame

BASE = ROOT/'results/polar_dec35_exploration_2026-11-11/count_growth'
MODES = ('fixed_fixed', 'fixed_live', 'live_fixed', 'live_live')


def scalar(model, pattern, raw, count, k, noise):
    return 2*model.amplitudes[pattern]*raw[model.positions[pattern]]/(noise+max(0,k-count-1)/model.n)


def finite():
    amplitude = np.ones((2,8))/np.sqrt(8)
    model = PolarModel(PolarCode(3,8,4), np.array([np.arange(8), np.arange(4,12)]), amplitude, 12)
    y = np.sin(np.arange(12))
    s = PolarScenario(model,y,3,.15)
    bank = CountBank(s,{0,11})
    states = [Counter({0:2}), Counter({0:1}), Counter({0:2,11:1})]
    for p in range(2):
        for state in states:
            raw = s.y-bank.matrix@bank.vector(state)
            direct = np.zeros(model.n)
            for w, num in state.items():
                branch, signs = model.symbols(w)
                direct[model.positions[branch]] += num*signs
            for scale in states:
                llr = scalar(model,p,raw,scale.total(),s.k,s.noise_var)
                var = .15+(s.k-scale.total()-1)/12 if scale.total()<2 else .15
                z = (y-direct)[model.positions[p]]
                expected = ((z+amplitude[p])**2-(z-amplitude[p])**2)/(2*var)
                np.testing.assert_allclose(llr,expected,atol=1e-13,rtol=0)
    return 18


def adapt(row, fresh):
    if fresh:
        arms = [row['arms'][name] for name in ('A','B')]
        return [dict(action=a['action'],cancel=a['meta']['cancellation_action'],bank=a['meta']['bank'],
                     cont=a['meta']['continuation']) for a in arms]
    arms = [row['arms'][name] for name in ('conditional_fourth','count_growth')]
    return [dict(action=a['action'],cancel=a['cancellation_action'],bank=a['bank'],cont=a['meta']) for a in arms]


def profile(labels, arm):
    truth, final = Counter(labels), Counter(dict(arm['cancel']))
    terminal = action_hash(final)
    q = arm['cont']['queries']
    at_final = {r['pattern'] for r in q if r['pre_action_sha256']==terminal}
    ever = {r['pattern'] for r in q}
    seen = set(arm['bank'])
    bank_patterns = {w >> 87 for w in seen}
    missing = Counter({w:c for w,c in truth.items() if w not in seen})
    h = 100-final.total()
    counts = Counter()
    for w,n in missing.items():
        pattern = w >> 87
        counts['queried_at_final' if pattern in at_final else 'earlier_only' if pattern in ever else 'never_in_continuation'] += n
    return dict(h=h, fitted_false=(final-truth).total(), unbanked_copies=missing.total(),
                banked_other_word_same_pattern=sum(c for w,c in missing.items() if w >> 87 in bank_patterns), **counts)


def replay(row, a, b):
    prefix_queries = a['cont']['queries']
    q = [r for r in b['cont']['queries'] if r['sweep']>=4]
    if not q:
        return None
    tick = time.perf_counter()
    model,_ = geometry(row['seed'])
    s, labels = make_frame(model,row['seed'],0)
    assert input_snapshot(s)==row['input_snapshot'] and labels==row['labels']
    bank = CountBank(s,b['bank'])
    fixed = Counter(dict(a['cancel']))
    fixed_raw = s.y-bank.matrix@bank.vector(fixed)
    changes = {r['query']:r for r in b['cont']['count_action_path']}
    old = set(a['bank'])
    truth = set(labels)
    retained = set(dict(b['action']))
    early_p = {r['pattern'] for r in prefix_queries}
    setup = time.perf_counter()-tick
    arms = {}
    for mode in MODES:
        tick = time.perf_counter()
        live = fixed.copy()
        raw = fixed_raw
        memo = PayloadMemo(PolarCode(model.b,model.code.n,model.code.crc_bits,128),enabled=True)
        result = set()
        paths = []
        for r in q:
            assert action_hash(live)==r['pre_action_sha256'] and s.k-live.total()==r['pending']
            pattern = r['pattern']
            llr = scalar(model,pattern,raw if mode.startswith('live') else fixed_raw,
                live.total() if mode.endswith('live') else fixed.total(),s.k,s.noise_var)
            key = hashlib.sha256(llr.tobytes()).hexdigest()
            payloads, _ = memo.decode_list(llr)
            ids = [model.word(pattern,payload) for payload in payloads]
            if mode=='live_live':
                assert ids==r['ids'] and key==r['llr_sha256']
            paths.append(dict(query=r['query'],llr=key,ids=ids,cache_hit=memo.last_hit))
            result.update(ids)
            if r['query'] in changes:
                change = changes[r['query']]
                assert dict(change['before'])==live
                live = Counter(dict(change['after']))
                if mode.startswith('live'):
                    raw = s.y-bank.matrix@bank.vector(live)
        assert dict(b['cancel'])==live
        new = result-old
        arms[mode]=dict(new_true=sorted(new & truth),new_false=sorted(new-truth),calls=memo.calls,hits=memo.hits,
            seconds=time.perf_counter()-tick, paths=paths)
    dynamic = set(arms['live_live']['new_true'])
    assert dynamic==(set(b['bank'])-old)&truth
    target = dynamic & retained
    no_fixed_raw = target-set(arms['fixed_fixed']['new_true'])-set(arms['fixed_live']['new_true'])
    return dict(seed=row['seed'],setup_seconds=setup, arms=arms, retained_dynamic_ids=sorted(target),
        absent_both_fixed_raw=sorted(no_fixed_raw), earlier_queried_pattern=sum(w >> 87 in early_p for w in target),
        changed_action_count=sum(int(r['query'] in changes) for r in q))


def main(fresh, out):
    cases = finite()
    folder = BASE/'confirmation/complete_128' if fresh else BASE/'main'
    checked_path = (BASE/'confirmation' if fresh else BASE)/'audit/outcomes.json'
    checked = json.loads(checked_path.read_bytes())
    assert checked['passed']
    manifest = json.loads((folder/'source_freeze.json').read_bytes())
    files = [ROOT/k for k in manifest['source_sha256']]
    assert all(digest(ROOT/k)==v for k,v in manifest['source_sha256'].items())
    seeds = range(7301,7429) if fresh else range(7101,7229)
    inputs = [folder/f'frame_{s}.json' for s in seeds]
    assert all(digest(p)==checked['input_sha256'][str(p.relative_to(ROOT))] for p in inputs)
    files += [*inputs, Path(__file__), checked_path, folder/'source_freeze.json',BASE/'feedback_attribution/design.json']
    binds = {str(p.relative_to(ROOT)):digest(p) for p in files}
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'freeze.json',binds)
    profiles, reports = [], []
    for p in inputs:
        r = json.loads(p.read_bytes())
        a,b = adapt(r,fresh)
        profiles.append(dict(seed=r['seed'],**profile(r['labels'],b)))
        record = replay(r,a,b)
        if record:
            write_json(out/f"extended_{r['seed']}.json",record)
            reports.append(record)
    total = sum(len(r['retained_dynamic_ids']) for r in reports)
    uncovered = sum(len(r['absent_both_fixed_raw']) for r in reports)
    nf = sum(bool(r['absent_both_fixed_raw']) for r in reports)
    bins = {}
    for name,lo,hi in [('zero',0,0),('one',1,1),('two',2,2),('three_to_five',3,5),('six_plus',6,100)]:
        selected = [r for r in profiles if lo<=r['h']<=hi]
        bins[name] = dict(frames=len(selected),correct_fitted_frames=sum(r['fitted_false']==0 for r in selected),
            **{k:sum(r.get(k,0) for r in selected) for k in ('unbanked_copies','queried_at_final','earlier_only',
            'never_in_continuation','fitted_false','banked_other_word_same_pattern')})
    sums = {m:dict(true=sum(len(r['arms'][m]['new_true']) for r in reports),
        false=sum(len(r['arms'][m]['new_false']) for r in reports),
        retained_dynamic_also_found=sum(len(set(r['retained_dynamic_ids']).intersection(r['arms'][m]['new_true'])) for r in reports),
        **{k:sum(r['arms'][m][k] for r in reports) for k in ('calls','hits','seconds')}) for m in MODES}
    result = dict(finite_cases=cases,frames=len(inputs),extended_frames=[r['seed'] for r in reports],arms=sums,
        retained_dynamic=total,also_on_earlier_pattern=sum(r['earlier_queried_pattern'] for r in reports),
        missing_both_fixed_numerators=uncovered,frames_missing_both=nf,gate=2*uncovered>total and nf>=2,
        setup_seconds=sum(r['setup_seconds'] for r in reports),endpoint_profile=bins,frames_profile=profiles)
    assert all(digest(ROOT/name)==sha for name,sha in binds.items())
    write_json(out/'summary.json',result)
    print({k:v for k,v in result.items() if k!='frames_profile'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('finite','development','fresh'))
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.mode=='finite':
        print(finite(),'finite scalar combinations passed')
    elif args.out is None:
        parser.error('--out required for a panel')
    else:
        main(args.mode=='fresh',args.out)
