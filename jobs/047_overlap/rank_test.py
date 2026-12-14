"""Conditional finite-bank certificate audit. The prefix test does not sample the 86-bit suffixes."""
from collections import Counter
from math import comb
from time import perf_counter

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta

import collisions as code


def packed(a):
    return [int.from_bytes(row, "big") for row in np.packbits(a, axis=1)]


def full(columns, rows):
    if rows.sum() < code.D:
        return False
    mask = int.from_bytes(np.packbits(rows), "big")
    pivots = [0]*257
    for col in columns:
        v = col & mask
        while v and pivots[v.bit_length()]:
            v ^= pivots[v.bit_length()]
        if not v:
            return False
        pivots[v.bit_length()] = v
    return True


PRIMARY = packed(code.G.T)
CHECK = packed(np.tile(code.B.T, 2))


def certificate(data, m):
    assert m.max() <= 2
    doubles = np.flatnonzero(m == 2)
    blocked = np.bincount(data[doubles].ravel(), minlength=code.N)
    for p in doubles:
        free = blocked[data[p]] == 1
        if not full(PRIMARY, free) or not full(CHECK, free):
            return "pair"
    for i in range(3):
        todo = np.flatnonzero((m == 1) & (code.GROUP == i))
        degree = blocked + np.bincount(data[todo].ravel(), minlength=code.N)
        while len(todo):
            stuck = []
            for p in todo:
                if full(PRIMARY, degree[data[p]] == 1):
                    degree[data[p]] -= 1
                else:
                    stuck.append(p)
            if len(stuck) == len(todo):
                return f"class{i}"
            todo = stuck
    return "pass"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions")
    book = code.bank()
    rng = np.random.default_rng(4705500)
    # Validate packed column elimination against the decoder's row elimination.
    for matrix, columns in ((code.G, PRIMARY), (np.tile(code.B, (2, 1)), CHECK)):
        for _ in range(256):
            keep = rng.uniform(size=254) < rng.uniform(.25, .95)
            assert full(columns, keep) == (code.solve(matrix[keep], np.zeros(keep.sum())) == 0)
    rng = np.random.default_rng(4705601)
    result = Counter()
    count, k = 1024, code.MAX_K
    start = perf_counter()
    while result.total() < count:
        m = np.bincount(rng.integers(code.P, size=k), minlength=code.P)
        if m.max() <= 2:
            result[certificate(book[0], m)] += 1
            if result.total() % 256 == 0:
                print(result, "elapsed", round(perf_counter()-start, 2), flush=True)
    passed = result["pass"]
    rank_error = beta.ppf(.99, count-passed+1, passed) if passed else 1.
    overflow = comb(k, 3)/code.P**2
    rounding = 2*code.N*ndtr(-code.STEP*np.sqrt(200*10**5.6)/2)
    print("Conditional rank failure upper, overflow upper, noise upper, total:", rank_error, overflow, rounding,
          rank_error+overflow+rounding)
