"""Paired one-round diagnostic. Success is scored only after the pass."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from receiver import OUT, Tree, feedback, power, radio, scl
from convolution import AllSigned


def first(obs, method):
    model = obs.model
    y = obs.y.copy()
    h = int(np.clip(np.rint(radio.estimate(obs)[0])+6, 1, 320))
    law = Tree(model.code)
    cls = feedback.Feedback if method == "one" else AllSigned
    start = perf_counter()
    with patch.object(feedback, "Derivative", lambda maximum: law):
        bank = cls(radio.project(obs, h), y, h, refine=True, method="joint")
    setup = perf_counter()-start
    queue = np.argsort(-bank.rank, kind="stable")[:h+5]
    code = scl.RepetitionPolarCode(model.b, 256, 16, 128)
    words = []
    for p in queue:
        llr = bank.llr(p, True)
        data, _ = code.decode_list(llr)
        if not len(data):
            continue
        gain = bank.positive-llr[code.encode(data[0]) == 1].sum()
        if gain < model.B*np.log(2.)-np.log(h-len(words)):
            continue
        w = model.word(p, data[0])
        words.append(w)
        y[model.positions[p]] -= model.symbols(w)[1]
        bank.identify(p)
        if len(words) == h:
            break
    return words, dict(setup=setup, seconds=perf_counter()-start)


def pair(seed):
    k, db = [(250, 220), (300, 300), (320, 350)][(seed-5100101)%3]
    m = power.geometry(seed, "unaware")
    obs, labels = radio.transmit(m, 0, seed, k, db/100)
    results = []
    for method in (["one", "all"] if seed%2 else ["all", "one"]):
        words, time = first(obs, method)
        results.append(dict(seed=seed, k=k, db=db, method=method, words=words, hit=sum(w in labels for w in words),
                            false=sum(w not in labels for w in words), **time))
    return results


if __name__ == "__main__":
    with (OUT/"launch.jsonl").open("x") as f, ProcessPoolExecutor(int(sys.argv[1]), initializer=scl.install) as pool:
        for result in pool.map(pair, range(5100101, 5100125)):
            for r in result:
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
