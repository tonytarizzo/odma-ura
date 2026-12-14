"""One paid SCL challenge on an occupied pattern after DEC-35's terminal magnitude search."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from bank_substitution import BASE, SEEDS, PolarCode, digest, geometry, input_snapshot, make_frame
from framework.polar_count_cavity import cavity_query
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank

ARMS = ('signed','weak','raw')


def odds(z,w,v):
    return float(np.sum(math.log(2.)-np.logaddexp(0.,-2*z*w/v)))


def finite():
    rng=np.random.default_rng(400102)
    for n in range(1,8):
        signs=np.array(list(product((-1,1),repeat=n)))
        for i in range(4):
            amp=rng.uniform(.1,1.1,n)
            w=amp*signs[rng.integers(1<<n)]
            z=rng.normal(size=n)
            v=rng.uniform(.2,2.)
            expected=-np.sum((z-w)**2)/(2*v)-logsumexp(-np.sum((z-signs*amp)**2,axis=1)/(2*v))+n*math.log(2.)
            np.testing.assert_allclose(odds(z,w,v),expected,atol=1e-12)
    return 28


def score(output,bank,truth):
    return dict(misses=(truth-output).total(),false=(output-truth).total(),floor=sum(n for w,n in truth.items() if w not in bank))


def stage(scenario,initial_bank,fit,prior_fit,prior_pattern,mode):
    tick=time.perf_counter()
    m=scenario.model
    bank=CountBank(scenario,initial_bank)
    raw=scenario.y-bank.matrix@bank.vector(fit)
    setup=time.perf_counter()-tick
    tick=time.perf_counter()
    h=scenario.k-fit.total()
    v=scenario.noise_var+h/m.n
    if mode=='raw':
        mag=np.abs(raw[m.positions]).sum(axis=1)
        if prior_fit==fit:
            mag[prior_pattern]=-np.inf
        p=int(np.argmax(mag))
        w=None
        ordered=[]
    else:
        free=np.asarray([key!=0 for key in m.keys])
        scores={}
        for word in fit:
            ix,phi=bank.atoms[word]
            z=raw[ix]+phi
            scores[word]=odds(z[free],phi[free],v) if mode=='signed' else float(raw[ix]@phi)
        ordered=sorted(fit,key=lambda word:(scores[word],word))
        w=ordered[0]
        p=m.split(w)[0]
    rank=time.perf_counter()-tick
    tick=time.perf_counter()
    llr,ctx=cavity_query(scenario,fit,raw,p,word=w)
    target=raw[m.positions[p]].copy()
    if w is not None:
        target+=m.symbols(w)[1]
    variance=scenario.noise_var+max(0,h+(w is not None)-1)/m.n
    assert ctx['variance']==variance
    np.testing.assert_array_equal(llr,2*m.amplitudes[p]*target/variance)
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096)
    assert np.array_equal(code.information,m.code.information)
    payload,metrics=code.decode_list(llr)
    ids=[m.word(p,i) for i in payload]
    search=time.perf_counter()-tick
    tick=time.perf_counter()
    fresh,_=bank.extend(ids)
    action,history=bank.refit(fit) if fresh else (fit,None)
    assert history is None or history['converged']
    final,completion=support_completion(scenario,action,bank.words)
    finish=time.perf_counter()-tick
    return dict(word=w,pattern=p,ranked=ordered,query_ids=ids,list_metrics=metrics.tolist(),new_ids=fresh,
                output=sorted(final.items()),fit=sorted(action.items()),completion=completion,
                times=dict(setup=setup,ranking=rank,query_physical_check_and_search=search,refit_readout=finish))


def contrast(rows,first,second):
    delta=[r[first]['misses']-r[second]['misses'] for r in rows]
    f=sum(r[second]['false']-r[first]['false'] for r in rows)
    return dict(saved=sum(delta),better=sum(x>0 for x in delta),worse=sum(x<0 for x in delta),ties=delta.count(0),
                leave_best=sum(delta)-max([0]+delta),extra_false=f,
                passes=sum(x>0 for x in delta)>=2 and sum(delta)-max([0]+delta)>0 and f<=sum(delta))


def run(out):
    tested=finite()
    tick=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    source={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('bank_challenge_design.md'),
                                        Path(__file__).with_name('bank_substitution.py'))}
    rows=[]
    for i,seed in enumerate(SEEDS):
        bp=BASE/'count_growth/main'/f'frame_{seed}.json'
        tp=BASE/'algebra/folded_terminal/main'/bp.name
        b,t=(json.loads(f.read_bytes()) for f in (bp,tp))
        truth=Counter(b['labels'])
        base=b['arms']['count_growth']
        prior=Counter(dict(base['cancellation_action']))
        assert (prior.total()==99)==t['eligible']
        if t['eligible']:
            mag=t['arms']['magnitude']
            trace=mag['trace']
            action=Counter(dict(mag['action']))
            fit=Counter(dict(trace['cancellation']))
            bank=set(base['bank']).union(trace['query_ids'])
        else:
            action=Counter(dict(base['action']))
            bank=set(base['bank'])
        original=score(action,bank,truth)
        old=mag['metrics'] if t['eligible'] else t['reference']
        assert (original['misses'],original['false'],original['floor'])==(old['misses'],old['false_copies'],old['multiplicity_capable_oracle_bank_miss_floor'])
        row=dict(seed=seed,eligible=t['eligible'],incumbent=original,source=[digest(bp),digest(tp)])
        if not t['eligible']:
            row.update({arm:original for arm in ARMS})
        else:
            model,_=geometry(seed)
            scenario,labels=make_frame(model,seed,0)
            assert input_snapshot(scenario)==b['input_snapshot'] and labels==b['labels']
            assert support_completion(scenario,fit,bank)[0]==action
            excess=fit-truth
            row.update(h=scenario.k-fit.total(),excess=sorted(excess.items()),queries={})
            for arm in ARMS[i%3:]+ARMS[:i%3]:
                q=stage(scenario,bank,fit,prior,trace['pattern'],arm)
                q['excess_ranks']=[j for j,w in enumerate(q.pop('ranked'),1) if w in excess]
                row[arm]=score(Counter(dict(q['output'])),bank.union(q['new_ids']),truth)
                row['queries'][arm]=q
        rows.append(row)
        (out/bp.name).write_text(json.dumps(row))
    comparisons={a+'_'+b:contrast(rows,a,b) for a,b in (('incumbent','signed'),('incumbent','weak'),('incumbent','raw'),
                                                          ('raw','signed'),('raw','weak'),('weak','signed'))}
    totals={arm:dict(sum((Counter(r[arm]) for r in rows),Counter())) for arm in ('incumbent',*ARMS)}
    surprise={arm:[(r['seed'],r['queries'][arm]['excess_ranks']) for r in rows if r.get('excess')] for arm in ARMS[:2]}
    times={arm:dict(sum((Counter(r['queries'][arm]['times']) for r in rows if r['eligible']),Counter())) for arm in ARMS}
    fresh={arm:dict(new=sum(len(r['queries'][arm]['new_ids']) for r in rows if r['eligible']),
                    frames_with_new=sum(bool(r['queries'][arm]['new_ids']) for r in rows if r['eligible'])) for arm in ARMS}
    result=dict(finite=tested,source=source,frames=len(rows),eligible=sum(r['eligible'] for r in rows),totals=totals,
                comparisons=comparisons,excess_ranks=surprise,time=times,discoveries=fresh,wall=time.perf_counter()-tick)
    print(json.dumps(result),flush=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
