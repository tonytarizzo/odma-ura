"""On common initial observations, measure actual retention and auxiliary mass on the left."""
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np

from receiver import OUT, Tree, feedback, power, radio, scl
from left import anchored, conventional, field, left_law


def left_check(code, llr, tagged):
    law = left_law(code.payload_bits)
    g = field(llr, True)
    _, norm = law.tree.infer(g)
    exact, scores = law.top(g, code.list_size)
    standard, _ = conventional(code, field(llr, False))
    fixed, _ = conventional(code, g)
    def measure(bits):
        s = (1.-2.*bits)@g
        return [float(np.exp(s-norm).sum()), int(np.any((bits == tagged).all(1)))]
    return [*measure(standard), *measure(fixed), *measure(exact)]


def probe(seed):
    k, db = [(250, 220), (300, 300), (320, 350)][(seed-5100101)%3]
    m = power.geometry(seed, "unaware")
    obs, labels = radio.transmit(m, 0, seed, k, db/100)
    h = int(np.clip(np.rint(radio.estimate(obs)[0])+6, 1, 320))
    law = Tree(m.code)
    with patch.object(feedback, "Derivative", lambda maximum: law):
        bank = feedback.Feedback(radio.project(obs, h), obs.y.copy(), h, refine=True, method="joint")
    queue = np.argsort(-bank.rank, kind="stable")[:h+5]
    code = scl.RepetitionPolarCode(m.b, 256, 16, 128)
    trials = []
    for p in queue:
        # No cancellation. Every list sees the same evidence.
        llr = bank.llr(p, True)
        results = []
        for name in ["standard", "forced", "exact", "both"]:
            start = perf_counter()
            if name in ("standard", "forced"):
                soft = llr.copy()
                if name == "forced":
                    soft[0] = 1024.
                words, _ = code.decode_list(soft)
            else:
                words, _ = anchored(code, llr, fixed=name == "both")
            sec = perf_counter()-start
            output = None
            if len(words) and bank.positive-llr[code.encode(words[0]) == 1].sum() >= m.B*np.log(2.)-np.log(h):
                output = m.word(p, words[0])
            results.append((output, sec))
        trials.append((int(p), llr, results))
    snapshot = []
    for p, llr, results in trials:
        truth = [w for w in labels if w >> m.b == p]
        row = dict(p=p, true=len(truth), hit=[int(w in truth) for w, _ in results],
                   false=[int(w is not None and w not in truth) for w, _ in results], seconds=[s for _, s in results])
        if len(truth) == 1:
            u = (m.symbols(truth[0])[1] < 0).astype(np.uint8)
            row["left"] = left_check(code, llr, u[:128]^u[128:])
        snapshot.append(row)
    return dict(seed=seed, k=k, db=db, masks=snapshot)


if __name__ == "__main__":
    scl.install()
    with (OUT/"retention.jsonl").open("x") as stream:
        for seed in range(5100101, 5100125):
            print(json.dumps(probe(seed), allow_nan=False), file=stream, flush=True)
