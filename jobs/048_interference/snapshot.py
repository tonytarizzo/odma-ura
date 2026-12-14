"""Diagnostic only. Simultaneous first SCL decisions with and without known placement multiplicities."""
import json

import numpy as np

from paired import OUT, fast_scl, load_at, radio, search
from feedback import Feedback
from structure import Derivative


def demap(obs, masks, messages=None):
    """Marginalize the binary signs of every other incident edge, omitting the queried sign's own prior."""
    model = obs.model
    at, amps = model.positions[masks], model.amplitudes[masks]
    y = obs.y.copy()
    np.add.at(y, at[:, 0], -amps[:, 0])
    sites = at[:, 1:].ravel()
    order = np.argsort(sites)
    ids, start, count = np.unique(sites[order], return_index=True, return_counts=True)
    result = np.empty(len(order))
    a = amps[:, 1:].ravel()
    if messages is not None:
        mean = messages[:, 1:].ravel()
    for d in np.unique(count):
        chosen = count == d
        edges = order[start[chosen, None]+np.arange(d)]
        signs = 1.-2.*((np.arange(1<<d)[:, None] >> np.arange(d)) & 1)
        residual = y[ids[chosen], None]-a[edges] @ signs.T
        score = -.5*residual**2/obs.noise_var
        likelihood = np.exp(score-score.max(1, keepdims=True))
        if messages is not None:
            weights = 1+mean[edges][:, None]*signs
        for edge in range(d):
            prob = likelihood
            if messages is not None:
                prob = likelihood*weights[:, :, :edge].prod(2)*weights[:, :, edge+1:].prod(2)
            plus = signs[:, edge] > 0
            result[edges[:, edge]] = np.log(prob[:, plus].sum(1))-np.log(prob[:, ~plus].sum(1))
    if not np.isfinite(result).all():
        raise ArithmeticError("Unresolved incident sign likelihood")
    return np.pad(result.reshape(len(masks), -1), ((0, 0), (1, 0)))


def sample(seed):
    model = radio.geometry(seed, 0)
    obs, labels = radio.transmit(model, 0, seed, 250, 2.40)
    masks = np.array([w>>86 for w in labels])
    counts = np.bincount(masks, minlength=model.p)
    code = fast_scl.RepetitionPolarCode(86, 256, 16, 128)
    codebook = Derivative()
    first = demap(obs, masks)
    second = demap(obs, masks, np.stack([codebook.message(row) for row in first]))
    raw, _ = radio.estimate(obs)
    h = int(np.clip(np.rint(raw)+6, 1, radio.MAX_K))
    assert h >= 82 and radio.MAX_K >= h
    scenario = radio.project(obs, h)
    banks = [search.Banks(scenario, obs.y, h, True), Feedback(scenario, obs.y, h, True, method="joint")]
    queues = [set(np.argsort(-b.rank, kind="stable")[:h+5]) for b in banks]
    for j, p in enumerate(masks):
        if counts[p] != 1:
            continue

        def hit(llr):
            payloads, _ = code.decode_list(llr)
            return bool(len(payloads) and model.word(int(p), payloads[0]) == labels[j])

        covered = [p in q for q in queues]
        blind = [ok and hit(bank.llr(p, True)) for ok, bank in zip(covered, banks)]
        yield [int(radio.GROUP[p]), *covered, *blind, hit(first[j]), hit(second[j])]


def summarize(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    assert [r["seed"] for r in rows] == [4801001+i for i in range(120) if load_at(i) == 250]
    a = np.array([row for frame in rows for row in frame["tags"]], int)
    print("tags, guard/joint coverage, blind guard/joint hits, known masks, known masks with sign feedback")
    for scope in ("all", "common"):
        for group in (-1, 0, 1, 2):
            use = np.ones(len(a), bool) if scope == "all" else a[:, 1:3].all(1)
            if group >= 0:
                use &= a[:, 0] == group
            print(scope, group, int(use.sum()), *a[use, 1:].sum(0))
    weights = np.random.default_rng(48001).multinomial(len(rows), np.full(len(rows), 1/len(rows)), size=10000)
    common = []
    for row in rows:
        t = np.asarray(row["tags"], int)
        common.append(t[t[:, 1:3].all(1)])
    n = np.array([len(t) for t in common])
    for hi, lo in ((4, 3), (6, 5), (6, 4)):
        u = np.array([(t[:, hi]-t[:, lo]).sum() for t in common])
        print("Common columns", hi, lo, "difference and 95% limits (pp)", 100*u.sum()/n.sum(),
              np.quantile(100*(weights@u)/(weights@n), [.025, .975]))


if __name__ == "__main__":
    path = OUT/"snapshot.jsonl"
    fast_scl.install()
    with path.open("x") as stream:
        for i in range(120):
            if load_at(i) == 250:
                seed = 4801001+i
                print(json.dumps(dict(seed=seed, tags=list(sample(seed)))), file=stream, flush=True)
    summarize(path)
