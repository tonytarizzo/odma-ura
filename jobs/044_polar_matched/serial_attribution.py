"""Serial shortlist-power attribution on the original pilot only; see serial_attribution.md."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import physical
import study
import tin_control as tin
import transfer
from framework.polar_repetition_scl import RepetitionPolarCode
from paper_curve_analysis import interval

OUT = study.OUT/'serial_attribution'


class Shortlist:
    def __init__(self, model, patterns, classes, levels):
        self.model, self.classes, self.levels = model, classes, levels
        self.counts = np.zeros((len(levels),model.n),dtype=np.int32)
        for c in range(len(levels)):
            at = model.positions[patterns[classes[patterns]==c]]
            self.counts[c] = np.bincount(at.ravel(),minlength=model.n)

    def others(self, p):
        counts = self.counts[:,self.model.positions[p]].copy()
        counts[self.classes[p]] -= 1
        if np.any(counts<0):
            raise ValueError('Tagged pattern absent from the current shortlist')
        return self.levels @ counts

    def remove(self, p):
        at, c = self.model.positions[p], self.classes[p]
        if np.any(self.counts[c,at]<=0):
            raise ValueError('Invalid cancellation from the remaining shortlist')
        self.counts[c,at] -= 1


def native(s, imaginary):
    m = s.model
    if not np.all(m.amplitudes==m.amplitudes[:,:1]):
        raise ValueError('This control requires constant occupied amplitudes within each pattern')
    levels, classes = np.unique(m.amplitudes[:,0]**2,return_inverse=True)
    code = RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
    if not np.array_equal(code.information,m.code.information):
        raise ValueError('Incompatible native information set')
    residual = s.y.copy()
    accepted, rounds, calls = {}, [], 0
    for _ in range(30):
        h = s.k-len(accepted)
        if not h:
            break
        scores = np.hypot(residual,imaginary)[m.positions].sum(1)
        patterns = np.argsort(-scores,kind='stable')[:h+5]
        shortlist = Shortlist(m,patterns,classes,levels)
        found = 0
        for p in patterns:
            at, a = m.positions[p], m.amplitudes[p]
            llr = 2*a*residual[at]/(s.noise_var+shortlist.others(p))
            payloads, _ = code.decode_list(llr)
            calls += 1
            if len(payloads):
                word = m.word(p,payloads[0])
                if word not in accepted:
                    accepted[word] = 1
                    residual[at] -= m.symbols(word)[1]
                    shortlist.remove(p)
                    found += 1
            if len(accepted)==s.k:
                break
        rounds.append(found)
        if not found:
            break
    return accepted, dict(calls=calls,rounds=rounds)


def trial(seed, versions):
    old = json.loads((tin.OUT/f'{seed}.json').read_text())
    tin.audit(old,seed,tin.version())
    target = OUT/f'{seed}.json'
    if target.exists():
        row = json.loads(target.read_text())
        audit(row,old,versions)
        return row
    start = time.perf_counter()
    m = physical.geometry(seed)
    setup = time.perf_counter()-start
    s, imag, labels = physical.frame(m,seed,2.70)
    hashes = dict(real=study.digest(s.y),imaginary=study.digest(imag),positions=study.digest(m.positions),
                  amplitudes=study.digest(m.amplitudes),information=study.digest(m.code.information))
    if labels!=old['labels'] or hashes!=old['hashes']:
        raise ValueError('Original pilot source or observation failed replay')
    row = dict(seed=seed,hashes=hashes,versions=versions,geometry_seconds=setup)
    for arm in (('serial','transfer38') if seed%2==0 else ('transfer38','serial')):
        start = time.perf_counter()
        if arm=='serial':
            action,meta = native(s,imag)
            row['serial_seconds'] = time.perf_counter()-start
            accepted = list(action)
            row.update(serial_action=sorted(action.items()),serial_first=accepted[:meta['rounds'][0]],
                       calls=meta['calls'],rounds=meta['rounds'])
        else:
            action,meta = transfer.run(s)
            previous = old['arms']['transfer38']
            if (sorted(action.items()) != [tuple(pair) for pair in previous['action']] or
                    previous['calls']!=meta['native']['calls'] or previous['rounds']!=meta['native']['rounds'] or
                    previous['first']!=meta['native_accepted'][:previous['rounds'][0]]):
                raise ValueError('Complete transfer did not reproduce its pilot trajectory')
            row.update(transfer_native=meta['native_accepted'],transfer_final=sorted(action.items()),
                       transfer_native_seconds=meta['native']['seconds'])
        if study.digest(s.y)!=hashes['real'] or study.digest(imag)!=hashes['imaginary']:
            raise ValueError('A receiver modified the shared observation')
    audit(row,old,versions)
    study.save(target,row)
    print(f'saved {seed}',flush=True)
    return row


def audit(row,old,versions):
    if (row['seed']!=old['seed'] or row['versions']!=versions or row['hashes']!=old['hashes'] or
            dict(row['transfer_final'])!=dict(old['arms']['transfer38']['action'])):
        raise ValueError('Invalid attribution release, observation or transfer output')
    for key in ('serial_action','transfer_final'):
        if len(row[key])!=len(dict(row[key])):
            raise ValueError('Duplicate action key')
        study.score(old['labels'],dict(row[key]))
    if (len(set(row['transfer_native']))!=len(row['transfer_native']) or len(row['transfer_native'])!=sum(old['arms']['transfer38']['rounds']) or
            len(row['serial_first'])!=row['rounds'][0] or sum(row['rounds'])!=len(row['serial_action']) or row['calls']<sum(row['rounds'])):
        raise ValueError('Invalid native stage trace')


def summarize(rows):
    names = ('shortlist_batch','shortlist_serial','transfer_native','transfer_final')
    totals = {a:Counter() for a in names}
    times = {a:[] for a in names}
    changes = Counter()
    loss = []
    for row in rows:
        old = json.loads((tin.OUT/f"{row['seed']}.json").read_text())
        labels, truth = old['labels'], set(old['labels'])
        b,t = old['arms']['shortlist_native'],old['arms']['transfer38']
        info = [(dict(b['action']),b['first'],b['calls'],b['rounds'],b['seconds']+old['geometry_seconds']),
                (dict(row['serial_action']),row['serial_first'],row['calls'],row['rounds'],row['serial_seconds']+row['geometry_seconds']),
                (dict.fromkeys(row['transfer_native'],1),t['first'],t['calls'],t['rounds'],row['transfer_native_seconds']+row['geometry_seconds']),
                (dict(row['transfer_final']),t['first'],t['calls'],t['rounds'],t['seconds']+old['geometry_seconds'])]
        losses = []
        for a,(action,first,calls,rounds,elapsed) in zip(names,info,strict=True):
            metrics = study.score(labels,action)
            losses.append(metrics['list_misses'])
            totals[a].update(metrics)
            totals[a].update(first_true=sum(w in truth for w in first),first_false=sum(w not in truth for w in first),
                             native_calls=calls,native_rounds=len(rounds))
            times[a].append(elapsed)
        loss.append(losses)
        init,final = set(row['transfer_native']),set(dict(row['transfer_final']))
        changes.update(true_add=len((final-init)&truth),true_remove=len((init-final)&truth),
                       false_add=len((final-init)-truth),false_remove=len((init-final)-truth))
    loss = np.asarray(loss)
    w = np.random.default_rng(441701).multinomial(16,np.full(16,1/16),size=5000)
    gains = {}
    for a,b in ((0,1),(1,3),(1,2),(2,3)):
        d = loss[:,a]-loss[:,b]
        draws = (w @ d)/4000
        gains[f'{names[a]}_minus_{names[b]}'] = dict(difference_pupe=float(d.sum()/4000),paired_95=interval(draws,draws),
                frames_positive_equal_negative=[int(sum(d>0)),int(sum(d==0)),int(sum(d<0))])
    return dict(frames=16,reused=True,db=270,totals={a:dict(totals[a],charged_mean=float(np.mean(times[a])),
                charged_p95=float(np.quantile(times[a],.95))) for a in names},gains=gains,transfer_message_changes=dict(changes))


if __name__=='__main__':
    path = Path(__file__).resolve()
    versions = dict(**tin.version(),serial=hashlib.sha256(path.read_bytes()+path.with_suffix('.md').read_bytes()).hexdigest())
    result = summarize([trial(seed,versions) for seed in tin.SEEDS])
    if not (OUT/'summary.json').exists():
        study.save(OUT/'summary.json',result)
    elif json.loads((OUT/'summary.json').read_text())!=result:
        raise ValueError('Existing summary failed replay')
    print(json.dumps(result,indent=2))
