"""Oracle diagnostic. Expose active masks, restrict observations to a single tag's support."""
import json
import sys

import numpy as np

from receiver import OUT, radio, scl
from layout import geometry
from physical_bound import fields


def independent(keys):
    basis = {}
    for v in keys:
        while v:
            pivot = v.bit_length()
            if pivot not in basis:
                basis[pivot] = v
                break
            v ^= basis[pivot]
        if not v:
            return False
    return True


def project(obs, labels):
    m = obs.model
    tags, data = map(np.stack, zip(*(m.symbols(w) for w in labels)))
    levels, group = np.unique(m.pattern_energy[tags], return_inverse=True)
    at = m.positions[tags]
    # All fixed signs are known once the active masks are revealed.
    y = obs.y.copy()
    np.add.at(y, at[:, 0], -data[:, 0])
    out = y[at].copy()
    hist = np.zeros((len(tags), 256, len(levels)), int)
    size = np.bincount(at[:, 1:].ravel(), minlength=m.n)
    ix = np.argsort(at[:, 1:].ravel(), kind="stable")
    ptr = np.r_[0, size.cumsum()]
    keys = list(map(int, m.keys))
    reveals = np.zeros(len(tags), int)
    for i, sites in enumerate(at):
        # Include the tag's fixed site in the independence check. Its observation must not aid other coordinates.
        links = {}
        for loc, site in enumerate(sites):
            for edge in ix[ptr[site]:ptr[site+1]]:
                other, j = divmod(int(edge), 255)
                if other != i:
                    links.setdefault(other, []).append((loc, j+1))
        for other, pairs in links.items():
            if independent(keys[j] for _, j in pairs):
                for loc, _ in pairs:
                    hist[i, loc, group[other]] += 1
            else:
                reveals[i] += 1
                for loc, j in pairs:
                    out[i, loc] -= data[other, j]
    np.testing.assert_array_equal(hist.sum(2)[reveals == 0], (size[at]-np.r_[0, np.ones(255, int)])[reveals == 0])
    llr = np.zeros_like(out)
    for t, e in enumerate(levels):
        ii = group == t
        llr[ii, 1:] = fields(out[ii, 1:]*16, hist[ii, 1:], levels, e, 256*obs.noise_var)
    llr[:, 0] = 1024.
    return tags, data, group, llr, reveals


def probe(profile, seed):
    k, db = [(250, 2.2), (300, 3.), (320, 3.5)][(seed-5100101)%3]
    model = geometry(seed, profile)
    obs, labels = radio.transmit(model, 0, seed, k, db)
    tags, data, group, llr, reveals = project(obs, labels)
    density = 255.-np.logaddexp(0., -llr[:, 1:]*np.sign(data[:, 1:])).sum(1)/np.log(2.)
    correct = []
    for i, soft in enumerate(llr):
        words, _ = model.code.decode_list(soft)
        correct.append(int(len(words) and model.word(tags[i], words[0]) == labels[i]))
    return dict(name=profile, seed=seed, k=k, db=db, reveals=reveals.tolist(), info=density.tolist(),
                group=group.tolist(), correct=correct)


def report(records):
    for k in [250, 300, 320]:
        for name in ["unaware", "mixed", "isolated"]:
            g = [r for r in records if r["name"] == name and r["k"] == k]
            if not g:
                continue
            assert len({r["seed"] for r in g}) == len(g)
            group, info, correct, reveals = [np.concatenate([r[key] for r in g]) for key in ("group","info","correct","reveals")]
            print(name, k, len(g), "reveals", np.sum(reveals), "mean bits, tail at 79 + 1/64, first valid correct")
            for a in range(3):
                x = info[group == a]
                print(a, len(x), np.round([x.mean(), (x >= 79).mean()+1/64, correct[group == a].mean()], 5))


if __name__ == "__main__":
    path = OUT/"tagged.jsonl"
    if sys.argv[1:] == ["--measure"]:
        scl.install()
        with path.open("x") as f:
            for seed in range(5100101, 5100125):
                for name in ["unaware", "mixed", "isolated"]:
                    print(json.dumps(probe(name, seed), allow_nan=False), file=f, flush=True)
    report(list(map(json.loads, path.open())))
