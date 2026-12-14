"""Physical-location ablation on the original development frames."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from chip_trial import HeldChip, RepetitionPolarCode, geometry, make_frame


def moments(est, p):
    physical = est.pos[p]
    group = physical % 8
    target = est.pi[p, group]
    other = (1 - 1 / est.P) / (est.sums[group] - target)
    correction = 1 / est.P - target * other
    mean = other * est.mean[physical] + correction * est.amp[p] * est.constant
    second = other * est.energy[physical] + correction * est.amp[p] ** 2
    return (est.h - 1) * mean, est.noise + (est.h - 1) * (second - mean ** 2)


def frame(seed, original):
    model, _ = geometry(seed)
    s, labels = make_frame(model, seed, 0)
    assert labels == original['truth']
    truth = set(labels)
    constant = np.array(model.keys, dtype=object) == 0
    est = HeldChip(model.positions, model.amplitudes, constant, model.n, s.y, s.noise_var, s.k)
    if seed == 7101:
        observation = s.y.copy()
        observation[0] += .125
        changed = HeldChip(model.positions, model.amplitudes, constant, model.n, observation, s.noise_var, s.k)
        np.testing.assert_allclose(est.pi[:, 0], changed.pi[:, 0], atol=1e-12, rtol=1e-12)
    code = RepetitionPolarCode(model.b, model.code.n, model.code.crc_bits, 128)
    scalar = s.noise_var + (s.k - 1) / model.n
    signal_var = np.ones(model.n) * s.noise_var
    tagged = {}
    for w in labels:
        p, symbols = model.symbols(w)
        tagged.setdefault(p, []).append(np.sign(symbols))
        signal_var[model.positions[p]] += model.amplitudes[p] ** 2 * ~constant
    calls = {arm: [] for arm in ('mean', 'variance', 'misaligned', 'aligned')}
    diagnostics = {arm: Counter() for arm in ('scalar', 'aligned', 'misaligned')}
    for j, p in enumerate(original['patterns']):
        at = model.positions[p]
        amp = model.amplitudes[p]
        mean, variance = moments(est, p)
        offset = variance.copy()
        offset[~constant] = np.roll(variance[~constant], (~constant).sum() // 2)
        l = {'mean': 2*amp*(s.y[at]-mean)/scalar, 'variance': 2*amp*s.y[at]/variance,
             'misaligned': 2*amp*(s.y[at]-mean)/offset, 'aligned': 2*amp*(s.y[at]-mean)/variance}
        np.testing.assert_allclose(l['aligned'], est.llr(p), rtol=1e-13, atol=1e-13)
        for arm, llr in l.items():
            payloads, _ = code.decode_list(llr)
            words = [model.word(p, u) for u in payloads]
            calls[arm].append(words)
            if arm == 'aligned':
                assert words == original['data']['held']['calls'][j]
        oracle = signal_var[at] - amp**2 * ~constant
        for signs in tagged.get(p, []):
            for arm, v in [('scalar', scalar), ('aligned', variance), ('misaligned', offset)]:
                llr = 2*amp*s.y[at]/scalar if arm == 'scalar' else l[arm]
                diagnostics[arm].update(chips=int((~constant).sum()), mse=float(((v-oracle)[~constant]**2).sum()),
                                        loss=float(np.logaddexp(0., -signs[~constant]*llr[~constant]).sum()))
    scores = {}
    for arm, observations in (calls | {k: original['data'][k]['calls'] for k in ('original', 'wide')}).items():
        first = {words[0] for words in observations if words}
        scores[arm] = dict(correct=len(first & truth), false=len(first - truth))
    return dict(seed=seed, scores=scores, diagnostics=diagnostics)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    rows = [frame(s, json.loads((folder/f'frame_{s}.json').read_bytes())) for s in range(7101, 7113)]
    result = dict(rows=rows, scores={k: sum((Counter(r['scores'][k]) for r in rows), Counter()) for k in rows[0]['scores']})
    for k in rows[0]['diagnostics']:
        d = sum((Counter(r['diagnostics'][k]) for r in rows), Counter())
        result.setdefault('diagnostics', {})[k] = {v: d[v]/d['chips'] for v in ('mse', 'loss')} | {'chips': d['chips']}
    result['aligned_beats_misaligned'] = sum(r['scores']['aligned']['correct'] > r['scores']['misaligned']['correct'] for r in rows)
    with (folder/'attribution.json').open('x') as file:
        json.dump(result, file, indent=2)
    print({k:v for k,v in result.items() if k != 'rows'})
