"""Independent B100 checks of the per-round approximations, including serial removal."""
from itertools import product
from time import perf_counter
from unittest.mock import patch

import numpy as np

from receiver import Tree, feedback, power, radio
from refine import AllBounded, Bounded, Compiled, Stronger, bound


def single_site(bank, p, j):
    m = bank.model
    site = m.positions[p, j]
    rows, col = np.nonzero(m.positions == site)
    q, a = bank.pi[rows, col], m.amplitudes[rows, col]
    discrete = np.isin(rows, list(bank.delta))
    mu = a*q*(col == 0)
    if isinstance(bank, Stronger):
        for i in np.flatnonzero(discrete & (col > 0)):
            mu[i] = bank.delta[rows[i]][col[i]]
        discrete &= (a > m.amplitudes[p, j]) | (rows == p) | bank.cleared[rows]
    tail = ~discrete
    residual = bank.y[site]-mu[tail].sum()
    v = bank.noise+(a*a*q-mu**2)[tail].sum()
    ids = np.flatnonzero(discrete & (rows != p) & ~bank.cleared[rows])
    mass = np.zeros(3)
    for state in product((-1, 0, 1), repeat=len(ids)):
        prob, u = 1., residual
        for i, t in zip(ids, state):
            c = col[i]
            mean = bank.delta[rows[i]][c] if c else a[i]*q[i]
            prob *= .5*(q[i]+t*mean/a[i]) if t else 1.-q[i]
            u -= a[i]*t
        mass += prob*np.exp(-.5*(u+np.array([-1., 0., 1.])*m.amplitudes[p, j])**2/v)
    return np.log(mass[0])-np.log(mass[2])


def check(seed, k, db):
    model = power.geometry(seed, "unaware")
    obs, _ = radio.transmit(model, 0, seed, k, db)
    h = int(np.clip(np.rint(radio.estimate(obs)[0])+6, 1, 320))
    law = Tree(model.code)
    # First compare rank and calibrated probabilities prior to sign feedback.
    def build(cls):
        start = perf_counter()
        with patch.object(feedback, "Derivative", lambda maximum: law):
            bank = cls(radio.project(obs, h), obs.y.copy(), h, True, method="joint")
        return bank, perf_counter()-start

    with patch.object(feedback.Feedback, "update_messages", lambda *args: None):
        ref, sec = build(feedback.Feedback)
        top = np.argsort(-ref.rank, kind="stable")[:h+5]
        for cls in (Compiled, Bounded):
            test, tim = build(cls)
            diff = test.rank-ref.rank
            np.testing.assert_array_equal(top, np.argsort(-test.rank, kind="stable")[:h+5])
            tol = bound(cls.radius)+1.e-9
            assert diff.min() >= -1.e-9 and diff.max() <= tol
            gap = np.max(abs(test.pi-ref.pi))
            assert gap <= tol/4
            print(seed, k, cls.__name__, "sec ref,test", round(sec, 4), round(tim, 4), "top,exact", len(top), test.exact,
                  "fraction", test.quick/test.pi.size, "min,max,prob", diff.min(), diff.max(), gap)
            del test
        del ref
    if k != 320:
        return
    for cls in (AllBounded, Stronger):
        bank, _ = build(cls)
        _, reps = np.unique(model.pattern_energy[top], return_index=True)
        for p in top[np.union1d(np.arange(4), reps)]:
            llr = bank.llr(p, True)
            overlaps = np.diff(bank.ptr)[bank.site[bank.lookup[p]]]
            for j in (0, 128, int(np.argmax(np.minimum(overlaps, 6)))):
                np.testing.assert_allclose(llr[j], single_site(bank, p, j), atol=5e-12)
            word = model.word(p, np.zeros(model.b, np.uint8))
            bank.y[model.positions[p]] -= model.symbols(word)[1]
            bank.identify(p)
        print(cls.__name__, "independent full-bank mixture checks passed.")


def overlaps(seed):
    """Finite-overlap test before cancellation. Exclude any rival carrying a known sign on the site."""
    k, db = [(250, 2.2), (300, 3.), (320, 3.5)][(seed-5100101)%3]
    model = power.geometry(seed, "unaware")
    obs, _ = radio.transmit(model, 0, seed, k, db)
    h = int(np.clip(np.rint(radio.estimate(obs)[0])+6, 1, 320))
    law = Tree(model.code)
    with patch.object(feedback, "Derivative", lambda maximum: law):
        bank = AllBounded(radio.project(obs, h), obs.y.copy(), h, True, method="joint")
    assert 0 < bank.levels.min() and bank.levels.max() < 2*bank.levels.min()
    sites = bank.site[:, 1:]
    known = np.bincount(bank.site[:, 0], minlength=model.n)[sites] > 0
    degree = np.diff(bank.ptr)[sites]-1
    different = np.zeros(sites.shape, bool)
    stronger = np.zeros(sites.shape, bool)
    for level in np.unique(bank.group):
        touch = np.bincount(sites[bank.group == level].ravel(), minlength=model.n)[sites] > 0
        different |= touch & (bank.group[:, None] != level)
        stronger |= touch & (bank.group[:, None] < level)
    # A failure needs just one stronger rival, or two with at least one weaker and neither stronger.
    two = ~stronger & different & (degree >= 2)
    def slope(radius):
        original = bank.y
        def llrs(sign):
            bank.y = original+sign*radius*np.sqrt(bank.rest)
            return np.stack([bank.llr(p, True)[1:] for p in bank.lookup])
        derivative = (llrs(1.)-llrs(-1.))/(2*radius)
        bank.y = original
        return derivative
    d1, d2 = slope(.0001), slope(.00005)
    np.testing.assert_allclose(d1, d2, atol=1.e-7, rtol=1.e-7)
    negative = d2 < -1.e-6
    assert not np.any(negative & ~(stronger | two | known))
    return k, np.array([x.sum() for x in (known, ~known, ~known & stronger, ~known & two, ~known & stronger & negative,
                                          ~known & two & negative, ~known & two & (degree == 2))])


if __name__ == "__main__":
    import sys
    if "--overlaps" in sys.argv:
        print("K, fixed omitted, variable, single witness, pair only, slope neg single, slope neg pair, pair only with degree two")
        data = [overlaps(seed) for seed in range(5100101, 5100125)]
        for k in (250, 300, 320):
            print(k, sum(r for load, r in data if load == k))
        raise SystemExit
    for j, (k, db) in enumerate([(250, 2.2), (300, 3.), (320, 3.5)]):
        check(5100101+j, k, db)
