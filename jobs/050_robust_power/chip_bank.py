"""Exact B100 construction for energy-weighted contacts, allowing nonuniform chip energies.

Each class has exactly uniform total energy across sites. Both tagged and rival densities in
the overlap criterion must be weighted by chip energy. This is not a decoding guarantee.
"""
import numpy as np

from contact import deal

N, M = 30000, 256


def shape(size, rng):
    """One class. Chip energies are measured in units of that class's mean chip energy."""
    if size not in (10922, 10924):
        raise ValueError("This construction is checked for the doubled Job 045 classes")
    d, high = divmod(size*M, N)
    low = N-high
    h = size*M/N
    u, v = h/d, h/(d+1)

    # A rounded prefix quota gives each row r_i high-degree chips. Its prefix energy
    # imbalance is at most (u-v)/2 because ideal high count per row is high*(d+1)/size.
    cumulative = np.arange(size+1)*(high*(d+1))
    rounded = (2*cumulative+size)//(2*size)
    r = np.diff(rounded)
    flow = (cumulative[1:-1]-size*rounded[1:-1])*((u-v)/size)

    # Reserve two cycles of row IDs at degree d. Every adjacent pair shares a site
    # in at least one cycle since d does not divide size.
    anchors = (2*size+d-1)//d
    index = np.arange(anchors*d)
    row = index % size
    fixed = np.bincount(row)
    at = np.empty((size, M), int)
    at[row, index//size] = index//d
    extra = np.arange(M) >= (M-r)[:, None]
    rest = (np.arange(M) >= fixed[:, None]) & ~extra
    at[rest] = deal(np.arange(anchors, low), M-r-fixed, rng)
    at[extra] = deal(np.arange(low, N), r, rng)

    # Transfer each prefix excess to the following row on the shared site.
    weight = np.where(extra, v, u)
    i = np.arange(size-1)
    cycle = ((i+1) % d == 0).astype(int)
    if np.any(at[i, cycle] != at[i+1, cycle]):
        raise ArithmeticError("Missing adjacent-row contact")
    weight[i, cycle] -= flow
    weight[i+1, cycle] += flow

    at = rng.permutation(N)[at]
    order = np.argsort(at, axis=1)
    return np.take_along_axis(at, order, 1), np.take_along_axis(weight, order, 1)


def bank(seed, energy):
    """Return sorted placement rows and paired chip amplitudes for a fixed public energy vector."""
    rng = np.random.default_rng([50143, seed])
    at = np.empty((len(energy), M), int)
    amp = np.empty_like(at, float)
    for e in np.unique(energy):
        rows = rng.permutation(np.flatnonzero(energy == e))
        sites, weight = shape(len(rows), rng)
        at[rows] = sites
        amp[rows] = np.sqrt(e*weight/M)
    return at, amp


if __name__ == "__main__":
    from envelope import design, solve, suffix
    from power import PEAK, SIZE, powers

    p, ref, noise = design()
    gamma = solve(p, ref, noise)[0]
    energy = powers("robust")
    at, amp = bank(5000192, energy)
    if at.shape != (SIZE, M) or np.any(np.diff(at, axis=1) <= 0) or amp.min() <= 0 or amp.max()**2*M > PEAK:
        raise ArithmeticError("Invalid placement or chip peak")
    np.testing.assert_allclose(np.einsum("ij,ij->i", amp, amp), energy, atol=1e-13, rtol=0.)
    levels = np.unique(energy)[::-1]
    densities = []
    for e in levels:
        rows = energy == e
        col = np.bincount(at[rows].ravel(), amp[rows].ravel()**2, minlength=N)
        densities.append(col*(N/(e*rows.sum())))
    w = np.stack(densities)
    np.testing.assert_allclose(w, 1., atol=1e-13, rtol=0.)
    target = np.max(ref/(noise[:, None, None]+suffix(p*ref)), axis=1)
    actual = levels/(noise[:, None]+np.triu(w@w.T/N)@(p*levels))
    np.testing.assert_allclose((actual/target).min(0), gamma, atol=1e-13, rtol=0.)
    print("class density max error", abs(w-1).max(), "peak times 256", amp.max()**2*M, "fraction", (actual/target).min())
