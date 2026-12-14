"""Paired constant-amplitude and balanced B100 paper-scale GMAC benchmark pilot."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(JOB))
from baselines.odma_polar import ODMAPolarBaseline
from benchmarks.polar_energy_geometry import balanced_energy
from framework import polar_count_growth  # Registered DEC-35 imports this native-REP provider lazily.
from framework.polar_decoders import run as registered
from framework.polar_tractable import PolarModel, PolarScenario, integer
from rollback_frames import native
from rollback_progressive import progressive  # Bind the lazy rollback dependency before the first fresh observation.

PHASE = ROOT/'results/polar_dec35_exploration_2026-11-11/paper_position/benchmark_pilot'
SEEDS = range(923101, 923107)
DB = (0., .5, 1.)
MAPPINGS = ('flat', 'balanced')
RECEIVERS = ('native', 'growth')
OPTIONS = dict(native_repetition=True, memoize=True, complete_support=True, progress_extra_sweep=True, count_growth=True)
DESIGN = '63bf65073eedd5902ee8a905f9a1eaf44c6943ea418b4ed655d3d62a6f38e9c5'


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def waveform_models(block):
    models, seconds = {}, {}
    tick = time.perf_counter()
    flat = np.full(block.positions.shape, np.sqrt(1./block.code_length))
    models['flat'] = PolarModel(block.polar, block.positions, flat, block.n)
    seconds['flat'] = time.perf_counter()-tick
    tick = time.perf_counter()
    energy, info = balanced_energy(block.positions, block.n)
    models['balanced'] = PolarModel(block.polar, block.positions, np.sqrt(energy), block.n)
    seconds['balanced'] = time.perf_counter()-tick
    return models, seconds, info


def draw_source(seed, k, b_total, n):
    rng = np.random.default_rng([671129,seed,0])
    bits = rng.integers(2,size=(k,b_total),dtype=np.uint8)
    return bits, [integer(row) for row in bits], rng.standard_normal(n)


def observation(model, labels, z, db):
    variance = 1./(2*model.B*10**(db/10.))
    y = z*np.sqrt(variance)
    for word in labels:
        p,v = model.symbols(word)
        y[model.positions[p]] += v
    return PolarScenario(model,y,len(labels),variance)


def decision(labels, action, bits):
    truth = Counter(labels)
    if any(type(w) is not int or not 0 <= w < 1<<bits or type(c) is not int or c<=0 for w,c in action.items()):
        raise ValueError('Invalid complete-message action')
    if sum(action.values())>len(labels):
        raise ValueError('Output exceeds the known number of users')
    matched = (truth & Counter(action)).total()
    return dict(list_misses=sum(c for w,c in truth.items() if w not in action), count_misses=len(labels)-matched,
        false_copies=sum(action.values())-matched, foreign_ids=len(set(action)-set(truth)),
        list_size=len(action), output_copies=sum(action.values()))


def receiver(mode, scenario):
    tick = time.perf_counter()
    if mode=='native':
        accepted, meta = native(scenario)
        counts = dict.fromkeys(accepted,1)
        return counts,dict(native=meta,accepted_in_order=list(accepted),accepted_round=list(accepted.values())),time.perf_counter()-tick
    if mode!='growth':
        raise ValueError('Unknown receiver')
    counts, meta = registered('DEC-35',scenario,**OPTIONS)
    elapsed = time.perf_counter()-tick
    if not meta['complete']:
        raise RuntimeError('DEC-35 failed to complete its frozen count fits')
    return counts, meta, elapsed


def source_hashes():
    paths = {ROOT/'pyproject.toml', ROOT/'uv.lock', ROOT/'tests/polar_paper_gmac_pilot_test.py', Path(__file__).resolve(), PHASE/'design.json'}
    for module in list(sys.modules.values()):
        loc=getattr(module,'__file__',None)
        if loc:
            path=Path(loc).resolve()
            if path.is_file() and path.is_relative_to(ROOT) and '.venv' not in path.relative_to(ROOT).parts and path.suffix=='.py':
                paths.add(path)
    return {str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in sorted(paths)}


def fingerprint(s):
    m=s.model
    return {k:digest(a.tobytes()) for k,a in dict(y=s.y,positions=m.positions,amplitudes=m.amplitudes,mean=m.mean,
        information=m.code.information,frozen=m.code.frozen).items()}


def geometry_checks(models):
    flat,bal=(models[m] for m in MAPPINGS)
    assert np.array_equal(flat.positions,bal.positions) and np.array_equal(flat.code.information,bal.code.information)
    assert np.all(np.diff(flat.positions,axis=1)>0)
    diagnostics={}
    for m,model in models.items():
        energy=model.amplitudes**2
        unit=float(np.max(np.abs(energy.sum(axis=1)-1)))
        load=np.bincount(model.positions.ravel(),weights=energy.ravel(),minlength=model.n)
        row=float(np.max(np.abs(load/(model.p/model.n)-1)))
        assert unit<1e-10 and (m!='balanced' or row<1.01e-10)
        diagnostics[m]=dict(max_packet_energy_error=unit,max_relative_resource_energy_error=row)
    assert np.all(flat.amplitudes==np.sqrt(1./flat.code.n))
    return diagnostics


def run_seed(seed,index,folder):
    tick=time.perf_counter()
    block=ODMAPolarBaseline(100,30000,seed,prefix_bits=13,code_length=512,crc_bits=16,list_size=128,max_iterations=30)
    base_setup=time.perf_counter()-tick
    models,setup,balance=waveform_models(block)
    tick=time.perf_counter()
    bits,labels,z=draw_source(seed,100,100,30000)
    source_seconds=time.perf_counter()-tick
    tick=time.perf_counter()
    checks=geometry_checks(models)
    # Independently check flat codeword placement against the original single-power encoder for all transmitted users.
    flat_sent=block.encode(bits)
    for word,physical in zip(labels,flat_sent,strict=True):
        np.testing.assert_array_equal(physical,models['flat'].waveform(word))
    waveform_delta=np.zeros(block.n)
    for w in labels:
        p,a=models['flat'].symbols(w)
        _,b=models['balanced'].symbols(w)
        waveform_delta[models['balanced'].positions[p]]+=b-a
    geometry_verification_seconds=time.perf_counter()-tick
    record=dict(seed=seed,frame=0,labels=labels,bits_sha256=digest(bits.tobytes()),standard_noise_sha256=digest(z.tobytes()),
        repeated_messages=100-len(set(labels)),pattern_collision_copies=100-len({w>>87 for w in labels}),common_setup_seconds=base_setup,
        mapping_setup_seconds=setup,balance=balance,energy_checks=checks,source_seconds=source_seconds,
        geometry_verification_seconds=geometry_verification_seconds,source_contract=block.metadata(),cases=[])
    for level,db in enumerate(DB):
        tick=time.perf_counter()
        scenarios={m:observation(models[m],labels,z,db) for m in MAPPINGS}
        channel_seconds=time.perf_counter()-tick
        tick=time.perf_counter()
        diff=float(np.max(np.abs(scenarios['balanced'].y-scenarios['flat'].y-waveform_delta)))
        assert diff<2e-14 and scenarios['balanced'].noise_var==scenarios['flat'].noise_var
        snapshots={m:fingerprint(scenarios[m]) for m in MAPPINGS}
        verify=time.perf_counter()-tick
        order=[(m,a) for m in (MAPPINGS if index%2==0 else reversed(MAPPINGS))
            for a in (RECEIVERS if (index+level)%2==0 else reversed(RECEIVERS))]
        cell=dict(db=db,noise_variance=scenarios['flat'].noise_var,channel_seconds=channel_seconds,observation_delta_error=diff,
            snapshots=snapshots,order=order,arms={m:{} for m in MAPPINGS})
        for m,a in order:
            counts,meta,t=receiver(a,scenarios[m])
            tick=time.perf_counter()
            assert fingerprint(scenarios[m])==snapshots[m]
            cell['arms'][m][a]=dict(action=sorted(counts.items()),metrics=decision(labels,counts,100),meta=meta,
                complete_wall_seconds=t,standalone_seconds_with_geometry=t+base_setup+setup[m])
            verify+=time.perf_counter()-tick
        for group in cell['arms'].values():
            native_meta=group['native']['meta']['native']
            comparison=group['growth']['meta']['native']
            group['native_aggregate_agreement']={k:native_meta[k]==comparison[k] for k in ('calls','valid_ids','rounds','residual_sha256')}
        cell['verification_seconds']=verify
        record['cases'].append(cell)
        print(json.dumps(dict(seed=seed,ebn0_db=db,stage='paired_cell_complete')),flush=True)
    save(folder/f'frame_{seed}.json',record)
    return record


def summarize(rows):
    if [r['seed'] for r in rows]!=list(SEEDS) or any([c['db'] for c in r['cases']]!=list(DB) for r in rows):
        raise ValueError('Require all preselected cases in the declared order')
    stats={}
    for j,db in enumerate(DB):
        cells=[r['cases'][j] for r in rows]
        total_users=sum(len(r['labels']) for r in rows)
        data={}
        for m in MAPPINGS:
            for r in RECEIVERS:
                arms=[c['arms'][m][r] for c in cells]
                counts={k:sum(a['metrics'][k] for a in arms) for k in arms[0]['metrics']}
                data[f'{m}_{r}']=dict(**counts,list_pupe=counts['list_misses']/total_users,count_pupe=counts['count_misses']/total_users,
                    observed_list_pupe_at_most_5_percent=counts['list_misses']/total_users<=.05,
                    standalone_seconds_with_geometry=sum(a['standalone_seconds_with_geometry'] for a in arms),
                    complete_wall_seconds=sum(a['complete_wall_seconds'] for a in arms),native_scl_calls=sum(a['meta']['native']['calls'] for a in arms))
                if r=='growth':
                    data[f'{m}_{r}']['continuation_scl_calls']=sum(a['meta']['continuation']['actual_scl_calls'] for a in arms)
        contrasts={}
        for (m,a),(n,b) in [(('flat','native'),('flat','growth')),(('balanced','native'),('balanced','growth')),
                (('flat','native'),('balanced','native')),(('flat','growth'),('balanced','growth'))]:
            margins=[c['arms'][m][a]['metrics']['list_misses']-c['arms'][n][b]['metrics']['list_misses'] for c in cells]
            copies=[c['arms'][m][a]['metrics']['count_misses']-c['arms'][n][b]['metrics']['count_misses'] for c in cells]
            contrasts[f'{m}_{a}_minus_{n}_{b}']=dict(list_misses_saved_by_second=margins,count_misses_saved_by_second=copies,
                list_wins_ties_losses=[sum(i>0 for i in margins),margins.count(0),sum(i<0 for i in margins)])
        stats[str(db)]=dict(frames=len(cells),users=total_users,arms=data,paired_contrasts=contrasts)
    return stats


def main(args):
    assert digest((PHASE/'design.json').read_bytes())==DESIGN
    design=read(PHASE/'design.json')
    assert design['geometries']==list(SEEDS) and design['snr_db']==list(DB)
    files=source_hashes()
    if args.preflight:
        result=subprocess.run([sys.executable,'-m','unittest','-v','tests.polar_paper_gmac_pilot_test'],cwd=ROOT,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        evidence=dict(passed=result.returncode==0 and 'Ran 4 tests' in result.stdout and result.stdout.strip().endswith('OK'),
            tests=result.stdout,source_sha256=files,design_sha256=DESIGN,target_frames_generated=0,
            python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform())
        save(PHASE/'preflight.json',evidence)
        if not evidence['passed']:
            raise ValueError(result.stdout)
        print(result.stdout,flush=True)
        return
    checked=read(PHASE/'preflight.json')
    assert checked['passed'] and checked['source_sha256']==files and checked['design_sha256']==DESIGN
    started=time.perf_counter()
    out=args.out.resolve()
    out.mkdir(parents=True)
    save(out/'freeze.json',dict(source_sha256=files,design_sha256=DESIGN,preflight_sha256=digest((PHASE/'preflight.json').read_bytes()),
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))
    for name,h in files.items():
        dest=out/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((ROOT/name).read_bytes())
        assert digest(dest.read_bytes())==h
    rows=[run_seed(seed,i,out) for i,seed in enumerate(SEEDS)]
    report=summarize(rows)
    assert all(digest((ROOT/k).read_bytes())==v for k,v in files.items())
    save(out/'summary.json',dict(panel=report,source_freeze_sha256=digest((out/'freeze.json').read_bytes()),
        elapsed_seconds=time.perf_counter()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*
        (1 if sys.platform=='darwin' else 1024),scope=design['interpretation']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--out',type=Path)
    main(parser.parse_args())
