"""Exact per-difference alias test for the original suffix, and a finite converse for all linear replacements."""
from fractions import Fraction
from math import comb

import numpy as np
from scipy.stats import beta

from collisions import D, FULL, P, bits, solve


def elias():
    n, r = 256, 49
    volume = sum(comb(n, j) for j in range(r+1))
    size = -(-volume // (1 << (n-D)))
    distance = Fraction(2*r*(n-r)*size, n*(size-1))
    assert size == 107 and distance < 80
    print("Minimum occupants:", size, "average distance upper:", distance, float(distance))


def ambiguous(d):
    if not d.any():
        return False
    # A second decomposition exists iff the shortened subspace has dimension >= 2.
    rows = FULL[(FULL @ d) % 2 == 0]
    return solve(rows, np.zeros(len(rows)), D-1) is None


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    elias()
    a, b = [sum(1 << (D-1-j) for j in ids) for ids in [(8, 34), (71, 82)]]
    assert ambiguous(bits(a ^ b)) and not ambiguous(bits(0))
    n = 100000
    rng = np.random.default_rng(4705801)
    count = sum(ambiguous(d) for d in rng.integers(2, size=(n, D), dtype=np.uint8))
    upper = beta.ppf(.99, count+1, n-count)
    print(count, "of", n, "same-prefix differences ambiguous. Upper:", upper)
    for k in (250, 320):
        print("K", k, "any such pair:", comb(k, 2)*upper/P, "fraction of reports involved:", (k-1)*upper/P)
