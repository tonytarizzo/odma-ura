"""Paired supplementary shortlist-power TIN control. See tin_control.md for the frozen design."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import physical
import study
from framework.polar_repetition_scl import RepetitionPolarCode
from paper_curve_analysis import interval
import transfer

SEEDS = range(1164400,1164416)
ARMS = ('complex_native','shortlist_native','transfer38')
OUT = study.OUT/'tin_control'


def shortlist_energy(model, patterns):
    positions = model.positions[patterns]
    return np.bincount(positions.ravel(), weights=(model.amplitudes[patterns]**2).ravel(), minlength=model.n)


def shortlist_native(s, imaginary):
    m = s.model
    code = RepetitionPolarCode(m.b, m.code.n, m.code.crc_bits, 128)
    if not np.array_equal(code.information, m.code.information):
        raise ValueError('Incompatible SCL information set')
    residual = s.y.copy()
    accepted, rounds, calls = {}, [], 0
    for _ in range(30):
        h = s.k-len(accepted)
        if not h:
            break
        ranks = np.hypot(residual,imaginary)[m.positions].sum(1)
        patterns = np.argsort(-ranks, kind='stable')[:h+5]
        energy = shortlist_energy(m, patterns)
        new = []
        for p in patterns:
            at, a = m.positions[p], m.amplitudes[p]
            interference = energy[at] - a**2
            if np.any(interference<0):
                raise ArithmeticError('Negative sum of other candidate chip powers')
            llr = 2*a*residual[at]/(s.noise_var+interference)
            payloads, _ = code.decode_list(llr)
            calls += 1
            if len(payloads):
                word = m.word(p,payloads[0])
                if word not in accepted:
                    accepted[word] = 1
                    new.append(word)
            if len(accepted)==s.k:
                break
        rounds.append(len(new))
        if not new:
            break
        for word in new:
            p, values = m.symbols(word)
            residual[m.positions[p]] -= values
    return accepted, dict(calls=calls,rounds=rounds)


def version():
    root = Path(__file__).resolve()
    h = hashlib.sha256()
    for f in (root, root.with_suffix('.md')):
        h.update(f.read_bytes())
    return dict(receiver_release=study.release(), supplement=h.hexdigest())


def trial(seed, versions):
    target = OUT/f'{seed}.json'
    if target.exists():
        audit(json.loads(target.read_text()), seed, versions)
        return
    start = time.perf_counter()
    model = physical.geometry(seed)
    setup = time.perf_counter()-start
    s, imag, labels = physical.frame(model, seed, 2.70)
    hashes = dict(real=study.digest(s.y), imaginary=study.digest(imag), positions=study.digest(model.positions),
                  amplitudes=study.digest(model.amplitudes), information=study.digest(model.code.information))
    row = dict(seed=seed, db=270, **versions, labels=labels, hashes=hashes, geometry_seconds=setup, arms={})
    for j in range(3):
        arm = ARMS[(seed+j)%3]
        t = time.perf_counter()
        if arm=='transfer38':
            action, meta = transfer.run(s)
            native = meta['native']
            accepted = meta['native_accepted']
        else:
            receiver = physical.native if arm=='complex_native' else shortlist_native
            action, native = receiver(s, imag)
            accepted = list(action)
        elapsed = time.perf_counter()-t
        if study.digest(s.y)!=hashes['real'] or study.digest(imag)!=hashes['imaginary']:
            raise ValueError(f'{arm} modified an input')
        first = accepted[:native['rounds'][0]]
        row['arms'][arm] = dict(action=sorted(action.items()), first=first, rounds=native['rounds'], calls=native['calls'],
                                metrics=study.score(labels, action), seconds=elapsed)
    audit(row, seed, versions)
    study.save(target,row)
    print(f'saved {seed}',flush=True)


def audit(row, seed, versions):
    if row['seed']!=seed or row['db']!=270 or any(row[k]!=v for k,v in versions.items()) or set(row['arms'])!=set(ARMS):
        raise ValueError('Invalid supplement trial')
    if len(row['labels'])!=250 or row['geometry_seconds']<=0:
        raise ValueError('Invalid frame')
    for arm in row['arms'].values():
        action = dict(arm['action'])
        if len(action)!=len(arm['action']) or arm['metrics']!=study.score(row['labels'], action):
            raise ValueError('Corrupt supplement action')
        if len(arm['first'])!=arm['rounds'][0] or arm['calls']<sum(arm['rounds']) or arm['seconds']<=0:
            raise ValueError('Invalid native or timing trace')


def summarize(rows):
    weights = np.random.default_rng(441601).multinomial(16,np.full(16,1/16),size=5000)
    summaries = {}
    for arm in ARMS:
        costs, totals = [], Counter()
        for r in rows:
            a = r['arms'][arm]
            totals.update(a['metrics'])
            totals.update(native_calls=a['calls'], native_rounds=len(a['rounds']), first_accepted=len(a['first']),
                          first_true=sum(w in set(r['labels']) for w in a['first']))
            costs.append(a['seconds']+r['geometry_seconds'])
        first_true, first_all = totals['first_true'], totals['first_accepted']
        summaries[arm] = dict(totals=dict(totals), membership_pupe=totals['list_misses']/4000,
                              count_pupe=totals['count_misses']/4000, first_false=first_all-first_true,
                              charged_seconds_mean=float(np.mean(costs)), charged_seconds_p95=float(np.quantile(costs,.95)))
    gains = {}
    for other in ('complex_native','transfer38'):
        delta = np.array([r['arms'][other]['metrics']['list_misses']-r['arms']['shortlist_native']['metrics']['list_misses']
                          for r in rows])
        draw = (weights @ delta)/4000
        gains[other] = dict(mean_pupe_saved=delta.sum().item()/4000,paired_95=interval(draw,draw),
                            frames_better_same_worse=[int(sum(delta>0)),int(sum(delta==0)),int(sum(delta<0))])
    native_gain = gains['complex_native']
    return dict(seeds=list(SEEDS),db=270,arms=summaries,pupe_saved_by_shortlist=gains,
                advance=native_gain['mean_pupe_saved']>=.05 and native_gain['paired_95'][0]>0)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    versions = version()
    if not args.summarize:
        for seed in SEEDS:
            trial(seed,versions)
    rows = [json.loads((OUT/f'{seed}.json').read_text()) for seed in SEEDS]
    for seed, row in zip(SEEDS, rows, strict=True):
        audit(row,seed,versions)
    print(json.dumps(summarize(rows),indent=2))
