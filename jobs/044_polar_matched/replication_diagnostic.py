"""Figure 3 reception checks on the original 16 shortlist-power pilot frames."""
import argparse
import json

import numpy as np

import physical
import study
import tin_control as tin
from framework.polar_repetition_scl import RepetitionPolarCode


def diagnose(seed):
    old = json.loads((tin.OUT / f'{seed}.json').read_text())
    model = physical.geometry(seed)
    s, imag, labels = physical.frame(model, seed, 2.70)
    hashes = dict(real=study.digest(s.y), imaginary=study.digest(imag), positions=study.digest(model.positions),
                  amplitudes=study.digest(model.amplitudes), information=study.digest(model.code.information))
    if hashes != old['hashes'] or labels != old['labels']:
        raise ValueError('Pilot waveform or source changed')
    truth = set(labels)
    prefixes = np.array([w >> model.b for w in labels])
    present = set(prefixes)
    rank = np.argsort(-np.hypot(s.y, imag)[model.positions].sum(1), kind='stable')[:s.k+5]
    code = RepetitionPolarCode(model.b, model.code.n, model.code.crc_bits, 128)
    shortlist_power = tin.shortlist_energy(model, rank)
    actual_power = tin.shortlist_energy(model, prefixes)
    original, oracle = [], []
    for p in rank:
        at, a = model.positions[p], model.amplitudes[p]
        for selected, other in ((original, shortlist_power[at] - a*a), (oracle, actual_power[at] - (p in present)*a*a)):
            if np.min(other) < -1e-14:
                raise ArithmeticError('Negative interference power')
            words, _ = code.decode_list(2*a*s.y[at]/(s.noise_var + np.maximum(other, 0.)))
            if len(words):
                selected.append(model.word(p, words[0]))
    base = old['arms']['shortlist_native']
    if original != base['first']:
        raise ValueError('Original first-round action changed')
    action, meta = tin.shortlist_native(s, np.zeros_like(imag))
    def counts(words):
        return [sum(w in truth for w in words), sum(w not in truth for w in words)]
    return dict(seed=seed, shortlisted_copies=int(np.isin(prefixes,rank).sum()), first_complex=counts(original),
                first_oracle=counts(oracle), first_real=counts(list(action)[:meta['rounds'][0]]),
                misses_complex=base['metrics']['list_misses'], misses_real=study.score(labels,action)['list_misses'],
                false_real=study.score(labels,action)['false_copies'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=tin.SEEDS)
    seed = parser.parse_args().seed
    result = diagnose(seed)
    study.save(study.OUT / 'replication_diagnostic' / f'{seed}.json', result)
    print(json.dumps(result), flush=True)
