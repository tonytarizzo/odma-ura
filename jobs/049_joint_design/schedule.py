"""Development check of switching list width during cancellation instead of a later recovery search."""
from collections import Counter
from copy import copy
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np

from panels import JOINT, FINAL, OUT, WINNER
from code_design import Tree, feedback, radio, sparse
from trials import branch, paired, verify, waveforms


def run(scenario):
    obs, m = scenario, scenario.model
    if not sparse.route(obs):
        return waveforms.run(obs, method="matched")
    estimate = int(np.clip(np.rint(radio.estimate(obs)[0]), 0, radio.MAX_K))
    total = min(estimate+6, radio.MAX_K)
    law = Tree(m.code)
    narrow = radio.transfer.RepetitionPolarCode(m.b, 256, 16, 128)
    wide = copy(m.code)
    wide.list_size = 512
    action, calls, rounds = Counter(), Counter(), []
    y, slow = obs.y.copy(), False

    for _ in range(30):
        h = total-action.total()
        if h <= 0 or y@y <= m.n*obs.noise_var+1.:
            break
        code = wide if slow or h < 16 else narrow
        if h >= 16:
            with patch.object(feedback, "Derivative", lambda maximum: law):
                bank = feedback.Feedback(radio.project(obs, h), y, h, refine=h >= 82, method="joint")
            rank = bank.rank
        else:
            rank = (y*y)[m.positions].sum(1)

        count = 0
        for p in np.argsort(-rank, kind="stable")[:h+5]:
            pos = m.positions[p]
            if h >= 16:
                llr = bank.llr(p, True)
                blank = bank.positive
            else:
                var = obs.noise_var+(h-count-1)/m.n
                llr = 2*m.amplitudes[p]*y[pos]/var
                blank = .5*(llr.sum()-m.pattern_energy[p]/var)
            payload, _ = code.decode_list(llr)
            calls[code.list_size] += 1
            if not len(payload):
                continue
            gain = blank-llr[code.encode(payload[0]) == 1].sum()
            if gain < m.B*np.log(2.)-np.log(h-count):
                continue
            w = m.word(p, payload[0])
            action[w] += 1
            y[pos] -= m.symbols(w)[1]
            if h >= 16:
                bank.identify(int(p))
            count += 1
            if count == h or (h < 16 and y@y <= m.n*obs.noise_var+1.):
                break
        rounds.append([code.list_size, count])
        if h < 16 or (not count and slow):
            break
        slow = count*16 < h
    return action, dict(estimate=estimate, budget=total, calls=dict(calls), rounds=rounds)


def test(seed, base):
    start = perf_counter()
    m = waveforms.geometry(seed, WINNER)
    setup = perf_counter()-start
    waveforms.check(m)
    obs, labels = radio.transmit(m, 0, seed, 250, 2.10)
    t = perf_counter()
    counts, meta = run(obs)
    row = dict(seed=seed, k=250, arm="switch", db=210, action=sorted(counts.items()), seconds=perf_counter()-t,
               setup=setup, final=radio.score(labels, counts), **meta)
    assert radio.score(labels, dict(base["action"])) == base["final"]
    return row, branch(obs, labels, base, FINAL)


def main(measure):
    with (OUT/"dev.jsonl").open() as f:
        base = [r for r in map(json.loads, f) if r["arm"] == JOINT and r["db"] == 210]
    assert [r["seed"] for r in base] == list(range(4900201, 4900225))
    path = OUT/"switch.jsonl"
    if measure:
        paired.fast_scl.install()
        with path.open("x") as f:
            for r in base:
                for row in test(r["seed"], r):
                    verify(row)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    from curve_stats import audit, means
    with path.open() as f:
        table = audit(map(json.loads, f), {"switch": [210], FINAL: [210]}, {r["seed"]: 250 for r in base})
    table.update({(r["seed"], JOINT, 210): verify(r) for r in base})
    print("miss %, false %, mean, p95 s and 128 / 512 / 4096 calls")
    for name in (JOINT, FINAL, "switch"):
        a = means([r["seed"] for r in base], table, name, [210])[:, 0]
        m = a.mean(0)
        print(name, np.round(np.r_[m[:2]*100, m[11], np.quantile(a[:, 11], .95), m[12:15]], 3))


if __name__ == "__main__":
    import sys
    main("--measure" in sys.argv)
