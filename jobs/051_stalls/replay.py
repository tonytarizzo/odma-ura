"""Trace signed list decisions without modifying them. Attach trial labels only after the receiver returns."""
import sys
from concurrent.futures import ProcessPoolExecutor
import json
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from receiver import OUT, evidence, feedback, paths, power, radio, scl, waveforms


def trace(obs):
    original = feedback.Feedback.llr
    model = obs.model
    events, rounds = [], []
    pending = None

    def llr(bank, p, discrete):
        nonlocal pending
        if pending is not None:
            raise RuntimeError("Expected one signed call per list")
        if not hasattr(bank, "serial_round"):
            bank.serial_round = len(rounds)
            rounds.append([bank.left, 0])
        rounds[bank.serial_round][1] += 1
        soft = original(bank, p, discrete)
        pending = bank, int(p)
        return soft

    def decode(code, soft):
        nonlocal pending
        if pending is None:
            return scl.decode_list(code, soft)
        bank, p = pending
        pending = None
        data, costs, check = paths(code, soft)
        valid = np.flatnonzero(check == 0)
        valid = valid[np.argsort(costs[valid], kind="stable")]
        payloads = data[valid, :code.payload_bits]
        if len(valid):
            i = valid[0]
            word = model.word(p, payloads[0])
            raw, own = evidence(bank, p, soft, payloads[0])
            events.append(dict(step=bank.serial_round, width=code.list_size, p=p, word=word,
                               room=bank.left, blank=raw-model.B*np.log(2.)+np.log(bank.left),
                               active=own-model.b*np.log(2.), rank=int((costs < costs[i]).sum()),
                               logmass=-costs[i]-logsumexp(-costs), score=bank.rank[p]))
        return payloads, costs[valid]

    with patch.object(feedback.Feedback, "llr", llr), patch.object(scl.PolarCode, "decode_list", decode), \
            patch.object(scl.RepetitionPolarCode, "decode_list", decode):
        action, meta = waveforms.run(obs, method="matched+cascade")
    if pending is not None:
        raise RuntimeError("Unconsumed signed call")
    return action, meta, events, rounds


def replay(row):
    model = power.geometry(row["bank_seed"], "unaware")
    obs, labels = radio.transmit(model, 0, row["seed"], row["k"], row["db"]/100)
    action, meta, events, rounds = trace(obs)
    assert dict(row["action"]) == action and row["final"] == radio.score(labels, action)
    assert {int(w): n for w, n in row["calls"].items()} == meta["calls"]
    occupied = {w >> model.b for w in labels}
    for event in events:
        word = event["word"]
        event.update(hit=word in labels, same=event["p"] in occupied, final=word in action)
    return dict(seed=row["seed"], k=row["k"], rounds=rounds, events=events, miss=row["final"]["miss"])


def selected():
    with (power.OUT/"check-fixed-extra.jsonl").open() as stream:
        return [r for r in map(json.loads, stream) if r["arm"] == "unaware.matched+cascade" and r["k"] >= 300]


def measure(workers):
    rows = selected()
    assert len(rows) == 24
    with (OUT/"trace.jsonl").open("x") as f, ProcessPoolExecutor(workers, initializer=scl.install) as pool:
        for r in pool.map(replay, rows):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(r["seed"], r["miss"], len(r["events"]), flush=True)


if __name__ == "__main__":
    measure(int(sys.argv[1]))
