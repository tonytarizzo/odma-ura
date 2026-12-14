"""Seven-chip allocation. The analytical argument and domain of the optimum are in the report."""
from itertools import combinations
from collections import Counter

import numpy as np

from waveforms import LEVELS, M, N, PEAK, PolarCode, radio
from code_design import Tree

HOT = np.arange(32, M, 32)
COLD = np.arange(1, 14, 2)


def checks():
    # Job 048's tail certificate excludes all asymmetric checks through weight 14.
    g = PolarCode(86, M).encode(np.eye(86, dtype=np.uint8)).T
    d = list(map(radio.integer, g[:128]^g[128:]))
    ids = {v: j for j, v in enumerate(d)}
    assert len(ids) == 128 and 0 not in ids
    triples = []
    for a, b in combinations(range(1, 128), 2):
        c = ids.get(d[0]^d[a]^d[b], -1)
        if c > b:
            triples.append((a, b, c))
    assert len(triples) == 59 and (32, 64, 96) in triples
    assert len({p for t in triples for p in combinations(t, 2)}) == 177
    deg = Counter(i for t in triples for i in t)
    assert deg.most_common(3)[0] == (64, 31) and deg[32] == deg[96] == 15
    assert max(deg[i] for i in range(1, 128) if i%32) == 3
    t = np.array(triples)
    supports = np.c_[np.full(len(t), 128), t, t+128]
    assert not np.any(np.bitwise_xor.reduce(g[supports], axis=1))
    return supports


def profiles(power):
    """Chip energies in units of 1/256 of the population-mean packet energy."""
    floor = (M*power-7*PEAK)/(M-7)
    e = np.full((3, M), floor)
    e[0] = power
    e[1, HOT] = e[2, COLD] = PEAK
    np.testing.assert_allclose(e.mean(axis=1), power)
    return e


def calculate():
    supports = checks()
    for p in LEVELS:
        e = profiles(p)
        lo = e[1, 0]
        val = e[:, supports].prod(axis=2).sum(axis=1)
        np.testing.assert_allclose(val, [59*p**7, PEAK**7+58*lo**4*PEAK**3, 59*lo**7])
        print("Packet, leading coefficients relative to flat (hot, cold)", p, val[1:]/val[0])

    # For a symmetric channel the rank-22 estimator's Bayes risk is constant on the whole supercode.
    # Thus even for the true subcode its reduction equals the expectation of squared prediction.
    model = Tree(PolarCode(86, M))
    noise = np.random.default_rng(49045).standard_normal((4096, M))
    for rivals in (249, 0):
        var = 1.28*10**(-.24) + rivals*M/N
        for p in LEVELS:
            e = profiles(p)
            gain = np.empty((len(noise), 3))
            for i, energy in enumerate(e):
                a = np.sqrt(energy/var)
                llr = 2*a*(a+noise)
                for j, row in enumerate(llr):
                    gain[j, i] = energy[1:] @ model.message(row)[1:]**2 / energy.sum()
            diff = gain[:, 1:]-gain[:, :1]
            print("Rivals, power, explained % (flat, hot, cold), paired SE vs flat (pp)", rivals, p,
                  100*gain.mean(0), 100*diff.std(0, ddof=1)/np.sqrt(len(gain)), flush=True)


if __name__ == "__main__":
    calculate()
