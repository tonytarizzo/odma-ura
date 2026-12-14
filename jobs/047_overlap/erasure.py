"""Oracle interference erasure with a uniform independent 255-sign interleaver. No decoder performance claims."""
from itertools import product

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom, hypergeom

from collisions import FULL, solve
from placement import CLASSES, ENERGY, M, N, P, WIDTH, _shuffle, positions


def check_tile():
    edges = np.array([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]])
    x = np.eye(4, dtype=int)[edges].sum(1)
    a, c = np.c_[x, x], np.c_[x, 1-x]
    assert np.array_equal(a @ a.T, c @ c.T)
    for tag in range(6):
        for mask in product(range(2), repeat=6):
            def clean(b):
                return b[tag] @ ((mask @ b) == 0)
            u, v = clean(x), clean(1-x)
            assert abs(u-v) <= 1 and clean(c) == u+v
    circuit = FULL[[31, 63, 95, 127, 159, 191, 223, 255]]
    assert not np.any(circuit.sum(0) % 2) and solve(circuit, np.zeros(8), 7) == 0


def error_curve(d, gamma):
    m = M-1
    i, j = np.arange(m+1)[:, None], np.arange(d+1)
    return hypergeom.pmf(j, m, d, i) @ ndtr(-np.sqrt(gamma*j))


def sample(seed=470987654, size=1024):
    rng = np.random.default_rng(470119)
    public = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    for j in (0, M-1):
        _shuffle(public, WIDTH[j])
    inverse = np.argsort(public.permutation(N))
    a, c = (np.sort(inverse[positions(seed, arm)], axis=1)[:, 1:] for arm in ("aligned", "complement"))
    assert FULL[:, 83].sum() == 64
    for cls in CLASSES:
        error = error_curve(64, ENERGY[cls.start]/M * 200*10**.25)
        masks = rng.integers(cls.start, cls.stop, size)
        results = []
        for p in masks:
            others = rng.integers(P, size=249)
            others = others[others < cls.stop]

            def clear(data):
                return np.bincount(data[others].ravel(), minlength=N)[data[p]] == 0

            left, balanced = clear(a), clear(c)
            diff = (left[2:-1].reshape(-1, 4).sum(1) - balanced[2:-1].reshape(-1, 4).sum(1))
            assert max(abs(diff)) <= 1
            m, u = np.count_nonzero(diff), balanced.sum()
            j = np.arange(m+1)
            risk = binom.pmf(j, m, .5) @ error[u+2*j-m]
            assert risk >= error[u]-1e-15
            results.append([m, error[u], risk, risk-error[u]])
        print("class start, mean discordant tiles, complement risk, random aligned risk, gap:", cls.start, np.mean(results, 0))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    check_tile()
    sample()
