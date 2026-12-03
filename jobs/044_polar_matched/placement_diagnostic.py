"""First complex-magnitude shortlist on five specified K250 transmitters."""
from importlib import import_module
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binom

import physical
from baselines.odma_polar import ODMAPolarBaseline

balanced = import_module('jobs.043_polar_balanced_load.receiver')
ARMS = ('13/512 balanced', '13/512 flat', '14/512 flat', '14/256 flat', '14/256 powers')
SEEDS = range(1145000, 1145032)
OUT = Path(__file__).resolve().parents[2] / 'results/dec44_diagnostic/placement.json'


def geometry(arm, seed):
    if arm == ARMS[0]:
        return balanced.geometry(seed)[0]
    if arm == ARMS[-1]:
        return physical.geometry(seed)
    prefix, chips = map(int, arm.split()[0].split('/'))
    block = ODMAPolarBaseline(100, 30000, seed, prefix_bits=prefix, code_length=chips)
    amp = np.broadcast_to(np.sqrt(block.pattern_energy / chips)[:, None], block.positions.shape)
    return physical.make_model(block.polar, block.positions, amp, block.n)


def copy_counts(prefix14, shortlist, prefix_bits):
    patterns = prefix14 >> (14 - prefix_bits)
    strata = prefix14 * 3 // (1 << 14)
    hit = np.isin(patterns, shortlist)
    return dict(hits=int(hit.sum()), class_hits=np.bincount(strata[hit], minlength=3).tolist(),
                class_users=np.bincount(strata, minlength=3).tolist(), occupied=len(np.unique(patterns)),
                false_prefixes=int((~np.isin(shortlist, patterns)).sum()))


def case(arm, seed):
    start = time.perf_counter()
    model = geometry(arm, seed)
    built = time.perf_counter()
    scenario, imag, words = physical.frame(model, seed, 2.70)
    observed = time.perf_counter()
    scores = np.hypot(scenario.y, imag)[model.positions].sum(1)
    shortlist = np.argsort(-scores, kind='stable')[:255]
    scored = time.perf_counter()
    assert len(np.unique(shortlist)) == 255
    prefix14 = np.array([w >> 86 for w in words])
    pb = model.p.bit_length() - 1
    row = copy_counts(prefix14, shortlist, pb)
    occupied_chips = model.positions[prefix14 >> (14 - pb)].ravel()
    overlaps = np.bincount(occupied_chips, minlength=model.n)[occupied_chips]
    row.update(prefix_bits=pb, shortlist=shortlist.tolist(), isolated_fraction=float(np.mean(overlaps == 1)),
               geometry_s=built-start, frame_s=observed-built, score_s=scored-observed)
    return prefix14, row


def summarize(frames):
    rng = np.random.default_rng(1145044)
    draws = rng.integers(len(frames), size=(10000, len(frames)))
    order = np.arange(len(frames))
    out, contrasts = {}, {}
    for arm in ARMS:
        rows = [f['arms'][arm] for f in frames]
        p, nc = map(int, arm.split()[0].split('/'))
        columns = np.arange(1 << p)
        theory = binom.pmf(columns, len(columns)-1, nc/30000) @ ((1-(columns+1)/len(columns))**249)
        out[arm] = {key:float(np.mean([r[key] for r in rows])) for key in
                    ('occupied', 'false_prefixes', 'geometry_s', 'frame_s', 'score_s', 'isolated_fraction')}
        out[arm]['isolated_prediction'] = float(theory)
        totals = np.sum([r['class_users'] for r in rows], axis=0)
        detected = np.sum([r['class_hits'] for r in rows], axis=0)
        out[arm].update(recall=float(detected.sum()/totals.sum()), class_recall=(detected/totals).tolist())
    for old, new in zip(ARMS, ARMS[1:]):
        a, b = ([f['arms'][arm] for f in frames] for arm in (old, new))
        delta = np.array([r['class_hits'] for r in b])-np.array([r['class_hits'] for r in a])
        users = np.array([r['class_users'] for r in a])
        assert np.array_equal(users, [r['class_users'] for r in b])
        for group in (range(3), [0], [1], [2]):
            h, t = delta[:,group].sum(1), users[:,group].sum(1)
            def change(idx):
                return h[idx].sum(-1)/t[idx].sum(-1)
            name = 'overall' if len(group) == 3 else f'class{group[0]+1}'
            contrasts.setdefault(f'{old} to {new}', {})[name] = dict(delta=float(change(order)),
                        interval=np.quantile(change(draws), [.025, .975]).tolist())
    return dict(arms=out, contrasts=contrasts)


def run():
    frames = []
    for i, seed in enumerate(SEEDS):
        rows, reference = {}, None
        start = i % len(ARMS)
        for arm in ARMS[start:] + ARMS[:start]:
            prefix14, rows[arm] = case(arm, seed)
            if reference is not None:
                np.testing.assert_array_equal(reference, prefix14)
            reference = prefix14
        frames.append(dict(seed=seed, prefix14=reference.tolist(), arms=rows))
    result = dict(db=2.70, k=250, list_size=255, bootstrap_seed=1145044, frames=frames, summary=summarize(frames))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    run()
