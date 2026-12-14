"""Sharp cost of universally ordered data-site channels for the variable-sign interference component."""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np

from receiver import power, radio
from contact import deal


def risks(counts, levels, n, chips, noise, rivals):
    # A uniformly tagged variable chip size-biases the degree of its site.
    grid = np.arange(chips, n+1)
    total = counts[:, None]*chips
    q, r = np.divmod(total, grid)
    square = grid*q*q+r*(2*q+1)
    return (chips+1)*noise/levels[:, None]+rivals*square/(total*sum(counts))


def allocation(costs, n, chips):
    if n < chips*len(costs) or np.any(np.diff(costs, axis=1) > 0):
        raise ValueError("Infeasible sizes or nonmonotone contacts")
    grid = np.unique(costs)
    def needs(t):
        return chips+(costs > t).sum(1)
    lo, hi = -1, len(grid)-1
    while hi-lo > 1:
        j = (lo+hi)//2
        if needs(grid[j]).sum() > n:
            lo = j
        else:
            hi = j
    sizes = needs(grid[hi])
    sizes[-1] += n-sizes.sum()
    assert (lo == -1 or needs(grid[lo]).sum() > n) and grid[hi] == costs[np.arange(len(costs)), sizes-chips].max()
    return sizes


@lru_cache(maxsize=1)
def design():
    levels, counts = np.unique(power.powers("unaware"), return_counts=True)
    noise = 1/(200*10**.22)
    costs = risks(counts, levels, 30000, 255, noise, 249)
    sizes = allocation(costs, 30000, 255)
    return sizes, costs[np.arange(3), sizes-255]


def bank(seed, profile):
    if profile not in ("isolated", "mixed"):
        raise ValueError(profile)
    base = power.powers("unaware")
    levels, counts = np.unique(base, return_counts=True)
    perm = np.random.default_rng([51910, seed]).permutation(radio.N)
    pools = np.split(perm, np.cumsum(design()[0])[:-1]) if profile == "isolated" else [perm]*len(levels)
    position = []
    for i, (pool, num) in enumerate(zip(pools, counts)):
        rng = np.random.default_rng([51911, seed, i])
        variable = deal(pool, np.full(num, 255), rng).reshape(-1, 255)
        degree = np.bincount(variable.ravel(), minlength=radio.N)[pool]
        if np.ptp(degree) > 1:
            raise ValueError("Unbalanced variable-site degrees")
        known = rng.choice(pool, num)
        while np.any(bad := (variable == known[:, None]).any(axis=1)):
            known[bad] = rng.choice(pool, bad.sum())
        position.append(np.column_stack((known, variable)))
    return power.waveforms.make(radio.PolarCode(85, 256, 16, 128), np.vstack(position), base)


def check():
    # Tiny exhaustions use physical incidence lists without the balanced-degree formula.
    cases = 0
    for n in range(4, 8):
        for na, nb in ((2, 2), (3, 2)):
            weights = np.array([.75, 1.25])
            costs = risks(np.array([na, nb]), weights, n, 2, .3, 8)
            sizes = allocation(costs, n, 2)
            optimum = np.inf
            for cut in range(2, n-1):
                peak = []
                for j, (users, size) in enumerate(((na, cut), (nb, n-cut))):
                    def score(rows):
                        d = np.bincount(np.ravel(rows), minlength=size)
                        return .9/weights[j]+8*(d@d)/(users*2*(na+nb))
                    possible = combinations_with_replacement(combinations(range(size), 2), users)
                    peak.append(min(score(a) for a in possible))
                optimum = min(optimum, max(peak))
            np.testing.assert_allclose(costs[np.arange(2), sizes-2].max(), optimum)
            cases += 1
    print("Physical optima", cases, "design", design())
    for profile in ("isolated", "mixed"):
        m = bank(5100101, profile)
        power.waveforms.check(m)
        contact = np.zeros(radio.N, int)
        for a in np.unique(m.pattern_energy):
            sites = np.unique(m.positions[m.pattern_energy == a])
            contact[sites] += 1
        print(profile, "sites by number of touching classes", np.bincount(contact))
        assert (contact.max() == 1) == (profile == "isolated")


if __name__ == "__main__":
    check()
