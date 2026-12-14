"""Frame-paired B100 encoder comparison at three complete receiver endpoints."""

import argparse
from collections import Counter
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

import diagnose_paper_gmac_pilot as pilot
import rollback_frames
import rollback_progressive

ROOT = pilot.ROOT
PHASE = pilot.PHASE.parent/'energy_balance_64'
DESIGN = '9902638aa848f71e47998ddab749960fc51919c86cf909a2b338e4d6367608e0'
SEEDS = range(924101,924165)
NAMES = ('native','rollback','growth')
DB = .5


def native_evidence(accepted, meta):
    return dict(accepted_in_order=list(accepted), accepted_round=list(accepted.values()),
                calls=meta['calls'], rounds=meta['rounds'], valid_ids=meta['valid_ids'], residual_sha256=meta['residual_sha256'])


def nested_endpoints(s):
    saved = []
    native = rollback_frames.native

    def record(sc):
        accepted, meta = native(sc)
        saved.append(native_evidence(accepted,meta))
        return accepted, meta

    start = time.perf_counter()
    with patch.object(rollback_frames,'native',record):
        growth, meta = pilot.registered('DEC-35',s,**pilot.OPTIONS)
    total = time.perf_counter()-start
    assert len(saved)==1 and meta['complete'] and len(meta['rollback_batches'])==4
    evidence = saved[0]
    residual = s.y.copy()
    for word in evidence['accepted_in_order']:
        p,v = s.model.symbols(word)
        residual[s.model.positions[p]] -= v
    assert pilot.digest(residual.tobytes())==evidence['residual_sha256']
    native_wall = meta['native_repetition_preparation_seconds']+meta['native']['seconds']
    actions = dict(native=dict.fromkeys(evidence['accepted_in_order'],1), rollback=dict(meta['rollback_action']), growth=growth)
    elapsed = dict(native=native_wall, rollback=native_wall+meta['rollback_seconds'], growth=total)
    return actions, elapsed, evidence, meta


def standalone_checks(s, actions, evidence, batches):
    start = time.perf_counter()
    accepted, meta = rollback_frames.native(s)
    native_wall = time.perf_counter()-start
    assert native_evidence(accepted,meta)==evidence and dict.fromkeys(accepted,1)==actions['native']
    start = time.perf_counter()
    action, separate = rollback_progressive.run(s,mode='ungated')
    rollback_wall = time.perf_counter()-start
    assert action==actions['rollback'] and separate['batches']==batches and separate['extra_calls']==32
    for k in ('calls','rounds','valid_ids','residual_sha256'):
        assert meta[k]==separate['native'][k]
    return dict(passed=True,native_seconds=native_wall,rollback_seconds=rollback_wall,accepted_in_order=list(accepted),
                accepted_round=list(accepted.values()),rollback_action=sorted(action.items()),calls=meta['calls'])


def run_seed(seed, idx, out):
    start = time.perf_counter()
    block = pilot.ODMAPolarBaseline(100,30000,seed,prefix_bits=13,code_length=512,crc_bits=16,list_size=128,max_iterations=30)
    common = time.perf_counter()-start
    models, setup, balancing = pilot.waveform_models(block)
    start = time.perf_counter()
    bits, labels, z = pilot.draw_source(seed,100,100,30000)
    sc = {m:pilot.observation(model,labels,z,DB) for m,model in models.items()}
    paired_source_seconds = time.perf_counter()-start
    start = time.perf_counter()
    checks = pilot.geometry_checks(models)
    delta = np.zeros(block.n)
    for word, expected in zip(labels,block.encode(bits),strict=True):
        p,a = models['flat'].symbols(word)
        _,b = models['balanced'].symbols(word)
        np.testing.assert_array_equal(models['flat'].waveform(word),expected)
        delta[block.positions[p]] += b-a
    error = float(np.max(np.abs(sc['balanced'].y-sc['flat'].y-delta)))
    assert error<2e-14 and sc['balanced'].noise_var==sc['flat'].noise_var
    snapshots = {m:pilot.fingerprint(s) for m,s in sc.items()}
    order = list(pilot.MAPPINGS[::1 if idx%2==0 else -1])
    row = dict(seed=seed,frame=0,ebn0_db=DB,labels=labels,bits_sha256=pilot.digest(bits.tobytes()),
               standard_noise_sha256=pilot.digest(z.tobytes()),snapshots=snapshots,energy_checks=checks,geometry_setup_seconds=common,
               mapping_setup_seconds=setup,balance=balancing,paired_source_seconds=paired_source_seconds,
               observation_delta_error=error,physical_verification_seconds=time.perf_counter()-start,
               repeated_messages=100-len(set(labels)),repeated_patterns=100-len({w>>87 for w in labels}),order=order,arms={})
    for m in order:
        actions, elapsed, evidence, meta = nested_endpoints(sc[m])
        audit = None
        if seed in (SEEDS[0],SEEDS[-1]):
            audit = standalone_checks(sc[m],actions,evidence,meta['rollback_batches'])
        assert pilot.fingerprint(sc[m])==snapshots[m]
        row['arms'][m] = dict(native_evidence=evidence,full_meta=meta,standalone_control=audit,endpoints={
            name:dict(action=sorted(actions[name].items()),metrics=pilot.decision(labels,actions[name],100),
                      seconds=elapsed[name],seconds_with_geometry=elapsed[name]+common+setup[m]) for name in NAMES})
    pilot.save(out/f'frame_{seed}.json',row)
    print(f'Completed paired frame {idx+1}/{len(SEEDS)} (seed {seed})',flush=True)


def infer(margins):
    n = len(margins[NAMES[0]])
    idx = np.random.default_rng(924065).integers(0,n,size=(50000,n))
    result = {}
    for name in NAMES:
        a = np.asarray(margins[name],dtype=int)
        assert len(a)==n and n>1
        plus, minus = int((a>0).sum()), int((a<0).sum())
        interval = np.percentile(a[idx].mean(axis=1),[2.5,97.5]).tolist()
        p = binomtest(plus,plus+minus,p=.5).pvalue if plus+minus else 1.
        omit = (a.sum()-a)/(n-1)
        result[name] = dict(count_miss_differences_flat_minus_balanced=a.tolist(),total_saved=int(a.sum()),
            mean_saved_per_frame=float(a.mean()),pupe_percentage_points_saved=float(a.mean()),bootstrap_95_points=interval,
            wins=plus,ties=n-plus-minus,losses=minus,exact_two_sided_sign_p=float(p),
            most_saved=int(a.max()),least_saved=int(a.min()),leave_one_frame_out_mean_range=[float(omit.min()),float(omit.max())])
    previous = 0.
    for i,name in enumerate(sorted(NAMES,key=lambda k:result[k]['exact_two_sided_sign_p'])):
        previous = max(previous,min(1.,(3-i)*result[name]['exact_two_sided_sign_p']))
        result[name]['holm_sign_p'] = previous
    return result


def summarize(out):
    totals = {m:{r:Counter() for r in NAMES} for m in pilot.MAPPINGS}
    margins = {r:[] for r in NAMES}
    repeats = Counter()
    digests = {}
    for idx,seed in enumerate(SEEDS):
        path = out/f'frame_{seed}.json'
        row = pilot.read(path)
        assert row['seed']==seed and row['ebn0_db']==DB and len(row['labels'])==100 and row['frame']==0
        digests[path.name] = pilot.digest(path.read_bytes())
        repeats.update({k:row[k] for k in ('repeated_messages','repeated_patterns')})
        for m in pilot.MAPPINGS:
            group = row['arms'][m]
            assert bool(group['standalone_control'])==(seed in (SEEDS[0],SEEDS[-1]))
            for r in NAMES:
                arm = group['endpoints'][r]
                assert arm['metrics']==pilot.decision(row['labels'],dict(arm['action']),100)
                totals[m][r].update(arm['metrics'])
                totals[m][r].update({k:arm[k] for k in ('seconds','seconds_with_geometry')})
                totals[m][r]['native_scl128_calls'] += group['full_meta']['native']['calls']
                if r!='native':
                    totals[m][r]['rollback_scl512_calls'] += 32
                if r=='growth':
                    totals[m][r]['continuation_scl128_calls'] += group['full_meta']['continuation']['actual_scl_calls']
        for r in NAMES:
            def misses(m):
                return row['arms'][m]['endpoints'][r]['metrics']['count_misses']
            margins[r].append(misses('flat')-misses('balanced'))
    for mapping in totals.values():
        for arm in mapping.values():
            arm.update({k:arm[v]/(100*len(SEEDS)) for k,v in [('count_pupe','count_misses'),('list_pupe','list_misses')]})
    return dict(frames=len(SEEDS),users=len(SEEDS)*100,totals=totals,paired=infer(margins),repeats=repeats,frame_sha256=digests)


def sources():
    paths = pilot.source_hashes()
    for p in (PHASE/'design.json',ROOT/'tests/polar_energy_balance_confirmation_test.py',Path(__file__).resolve()):
        paths[str(p.relative_to(ROOT))] = pilot.digest(p.read_bytes())
    return paths


def main(preflight):
    assert pilot.digest((PHASE/'design.json').read_bytes())==DESIGN
    d = pilot.read(PHASE/'design.json')
    assert d['range_inclusive']==[SEEDS[0],SEEDS[-1]] and d['ebn0_db']==DB and d['endpoints']==list(NAMES)
    files = sources()
    if preflight:
        tests = subprocess.run([sys.executable,'-m','unittest','-v','tests.polar_paper_gmac_pilot_test',
            'tests.polar_energy_balance_confirmation_test'],cwd=ROOT,capture_output=True,text=True)
        print(tests.stderr,flush=True)
        tests.check_returncode()
        pilot.save(PHASE/'preflight.json',dict(design_sha256=DESIGN,source_sha256=files,tests=tests.stderr,passed=True,
            target_frames_generated=0))
        return
    freeze = pilot.read(PHASE/'preflight.json')
    assert freeze['passed'] and freeze['design_sha256']==DESIGN and freeze['source_sha256']==files
    out = PHASE/'main'
    out.mkdir()
    start = time.perf_counter()
    pilot.save(out/'freeze.json',dict(source_sha256=files,design_sha256=DESIGN,
        preflight_sha256=pilot.digest((PHASE/'preflight.json').read_bytes()),python=sys.version,numpy=np.__version__,
        scipy=pilot.scipy.__version__,platform=platform.platform()))
    for name,h in files.items():
        target = out/'source'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
        assert pilot.digest(target.read_bytes())==h
    for idx,seed in enumerate(SEEDS):
        run_seed(seed,idx,out)
    summary = summarize(out)
    assert all(pilot.digest((ROOT/k).read_bytes())==v for k,v in files.items())
    pilot.save(out/'summary.json',dict(**summary,elapsed_seconds=time.perf_counter()-start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        freeze_sha256=pilot.digest((out/'freeze.json').read_bytes())))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    main(parser.parse_args().preflight)
