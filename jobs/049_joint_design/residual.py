"""Retrospective labels on the saved 048 fitted actions. All rollback features take only y, model and noise."""
from collections import Counter
from copy import copy
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np

from waveforms import paired, radio
from code_design import Tree, feedback


def subtract(obs, action):
    y = obs.y.copy()
    for word, count in action.items():
        p, x = obs.model.symbols(word)
        y[obs.model.positions[p]] -= count*x
    return y


def assess(obs, y, words, tree):
    m = obs.model
    lookup = [m.symbols(word) for word in words]
    p, x = map(np.array, zip(*lookup))
    at, a = m.positions[p], m.amplitudes[p]
    # Include the average interference still uncancelled. Do not use inactive message labels.
    v = max(obs.noise_var, y@y/m.n)
    r = y[at]
    dot = (x*r).sum(1)
    corr = -dot/np.sqrt(v*m.pattern_energy[p])
    blank = (dot+.5*m.pattern_energy[p])/v
    local = (r*r).sum(1)/v
    llr = 2*a*(r+x)/v
    gain = np.sum(np.logaddexp(llr[:, 1:]/2, -llr[:, 1:]/2)-np.log(2.), axis=1)+llr[:, 0]/2
    if tree is not None:
        gain += [tree.message(l, evidence=True)[2] for l in llr]
    own = (dot+m.pattern_energy[p])/v-gain
    return np.stack([corr, local, -blank, -own, local+np.sqrt(2*m.code.n)*corr], axis=1)


def revise(obs, action, release=True, width=512, rounds=3):
    """Test the strength of each accepted payload against other payloads on its placement."""
    y = subtract(obs, action)
    model, keep = obs.model, action.copy()
    excess = float(y@y-model.n*obs.noise_var)
    def reported(length, energy):
        return int(np.clip(np.rint(length+max(0., energy)/model.pattern_energy.min()), 0, radio.MAX_K))

    meta = dict(excess=excess, released=[], calls=0, rounds=[], reported=reported(action.total(), excess))
    if excess < 6.:
        return action, meta
    law = Tree(model.code)
    if release and action and (rounds == 3 or excess < 80.):
        words = list(action)
        odds = -assess(obs, y, words, law)[:, 3]
        for j in np.argsort(odds)[:4]:
            if odds[j] >= model.b*np.log(2.):
                break
            w = words[j]
            meta["released"].append(w)
            p, x = model.symbols(w)
            y[model.positions[p]] += x
        keep -= Counter(meta["released"])

    code = copy(model.code)
    code.list_size = width
    for _ in range(rounds):
        if keep.total() >= radio.MAX_K or y@y <= model.n*obs.noise_var+1.:
            break
        new = radio.Observation(model, y, obs.noise_var, 0)
        h = min(radio.MAX_K-keep.total(), max(1, int(np.rint(radio.estimate(new)[0])))+6)
        with patch.object(feedback, "Derivative", lambda maximum: law):
            bank = feedback.Feedback(radio.project(new, h), y, h, refine=h >= 82, method="joint")
        count = 0
        for p in np.argsort(-bank.rank, kind="stable")[:h+5]:
            llr = bank.llr(p, True)
            payload, _ = code.decode_list(llr)
            meta["calls"] += 1
            if not len(payload):
                continue
            gain = bank.positive-llr[code.encode(payload[0]) == 1].sum()
            if gain < model.B*np.log(2.)-np.log(h-count):
                continue
            word = model.word(p, payload[0])
            keep[word] += 1
            y[model.positions[p]] -= model.symbols(word)[1]
            bank.identify(int(p))
            count += 1
            if count == h:
                break
        meta["rounds"].append(count)
        if not count:
            break
    meta["reported"] = reported(keep.total(), y@y-model.n*obs.noise_var)
    return keep, meta


def replay(row):
    model = radio.geometry(row["seed"], 0)
    obs, labels = radio.transmit(model, 0, row["seed"], row["k"], row["db"]/100)
    act = Counter(dict(row["action"]))
    assert radio.score(labels, act) == row["final"]
    rows = []
    for release in (False, True):
        start = perf_counter()
        out, info = revise(obs, act, release)
        sec = perf_counter()-start
        rows.append(dict(seed=row["seed"], base=row["final"], release=release, extra=sec,
                         final=radio.score(labels, out), details=info, action=sorted(out.items())))
    return rows


def diagnose(row):
    model = radio.geometry(row["seed"], 0)
    obs, labels = radio.transmit(model, 0, row["seed"], row["k"], row["db"]/100)
    act, truth = Counter(dict(row["action"])), Counter(labels)
    miss, wrong = truth-act, act-truth
    assert radio.score(labels, act) == row["final"]
    count = Counter(w >> model.b for w in labels)
    aliases = sum(count[w >> model.b] > 1 for w in miss.elements())
    same = sum(bool(count[w >> model.b]) for w in wrong.elements())
    y = subtract(obs, act)
    extra = y@y-obs.noise_var*model.n
    ranked = np.array(list(act))
    scores = assess(obs, y, ranked, Tree(model.code))
    rank = np.argsort(np.argsort(-scores, axis=0), axis=0)
    errors = np.array([w in wrong for w in ranked])
    a = rank[errors]
    return [miss.total(), aliases, wrong.total(), same, extra, row["estimate"], act.total()], a, scores[errors], scores[~errors]


def run(workers=0):
    rows = [r for path in sorted(paired.OUT.glob("finalist-*.jsonl")) for r in map(json.loads, path.read_text().splitlines())
            if r["db"] == 240 and r["k"] == 250 and r["arm"] == "joint"]
    assert len(rows) == len({r["seed"] for r in rows}) == 96
    if workers:
        from concurrent.futures import ProcessPoolExecutor
        from waveforms import OUT
        with (OUT/"rescue.jsonl").open("x") as stream, ProcessPoolExecutor(workers, initializer=paired.fast_scl.install) as pool:
            for pair in pool.map(replay, rows):
                for out in pair:
                    print(json.dumps(out), file=stream, flush=True)
        return
    data, ranks, bad, good = zip(*(diagnose(row) for row in rows))
    data = np.array(data)
    np.set_printoptions(precision=2, suppress=True)
    print("missed, of which prefix collisions, false, of which same prefix, excess energy, Khat, output")
    for a, b in [(0, 4), (5, 12), (13, 24), (25, 320)]:
        sub = data[(data[:, 0] >= a) & (data[:, 0] <= b)]
        if len(sub):
            print(a, b, len(sub), sub.mean(0), "energy range", np.quantile(sub[:, 4], [0., .5, 1.]))
    print("total", data.sum(0))
    print("corr, local, -blank, -active, local+corr")
    ranks, bad, good = map(np.vstack, (ranks, bad, good))
    for top in (1, 2, 4, 8, 16):
        print("wrong in top", top, (ranks < top).sum(0))
    for q in (.05, .5, .95, .995, .999):
        print("q", q, "bad", np.quantile(bad, q, axis=0), "good", np.quantile(good, q, axis=0))


if __name__ == "__main__":
    from argparse import ArgumentParser
    p = ArgumentParser()
    p.add_argument("--replay-workers", type=int, default=0)
    run(p.parse_args().replay_workers)
