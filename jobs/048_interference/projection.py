"""Exact overlap check and finite-load cross moments for the original public bank."""
from itertools import combinations
from math import comb

import numpy as np
from scipy.sparse import csr_matrix

from paired import radio


def independent(blocks):
    """Eliminate independent binary row systems in parallel using two uint64 words."""
    a, b = (np.ascontiguousarray(chunk) for chunk in np.moveaxis(blocks, 2, 0))
    ok = np.ones(len(a), bool)
    for j in range(a.shape[1]):
        x, y = a[:, j:j+1], b[:, j:j+1]
        ok &= ((x | y) != 0).ravel()
        lo = x & -x
        hi = (y & -y)*(x == 0)
        other = np.s_[:, j+1:]
        change = ((a[other] & lo) | (b[other] & hi)) != 0
        a[other] ^= change*x
        b[other] ^= change*y
    return ok


def ranks(model, g):
    """All projected rival signs are independent if each selected set of rows has full rank."""
    pos = model.positions[:, 1:]
    packed = np.packbits(np.pad(g[1:], [(0, 0), (0, 42)]), axis=1).view(np.uint64)
    p, m = pos.shape
    a = csr_matrix((np.ones(pos.size, np.int16), pos.ravel(), np.arange(p+1)*m), shape=(p, model.n))
    t = a.T.tocsr()
    large = maximum = 0
    for i in range(0, p, 64):
        overlap = (a[i:i+64] @ t).toarray()
        np.fill_diagonal(overlap[:, i:], 0)
        maximum = max(maximum, int(overlap.max()))
        # The derivative verifier proves no variable-sign dependency through size six.
        block, q = np.nonzero(overlap >= 7)
        large += len(q)
        sites = np.zeros((64, model.n), bool)
        sites[np.arange(64)[:, None], pos[i:i+64]] = True
        lengths = overlap[block, q]
        for n in np.unique(lengths):
            ids = np.flatnonzero(lengths == n)
            selected = sites[block[ids, None], pos[q[ids]]]
            cols = np.nonzero(selected)[1].reshape(-1, n)
            good = independent(packed[cols])
            if not good.all():
                raise AssertionError((i+block[ids[~good]], q[ids[~good]]))
    print("Full-rank projections", p*(p-1), "overlap >= 7", large, "maximum overlap", maximum)


def short_checks(g):
    """Lift the weight-four derivative checks through the fixed coordinate to weight seven."""
    d = g[:128] ^ g[128:]
    keys = d[:, :22] @ (1 << np.arange(22))
    index = {int(v): i for i, v in enumerate(keys)}
    checks = []
    for i, j in combinations(range(1, 128), 2):
        k = index.get(keys[0] ^ keys[i] ^ keys[j], 0)
        if k > j:
            cols = np.array([128, i, j, k, i+128, j+128, k+128])
            assert not np.any(g[cols].sum(0) % 2)
            checks.append(cols)
    assert len(checks) == 59
    return np.stack(checks)


def polynomial(model, sites, noise):
    """Coefficients of E[product_j Y_j²] in the falling factorial basis, on six unbiased sites."""
    n = len(sites)
    assert n <= 6 and not np.isin(sites, model.positions[:, 0]).any()
    row = np.zeros((model.p, n))
    for j, site in enumerate(sites):
        match = np.nonzero(model.positions == site)[0]
        row[match, j] = model.pattern_energy[match]
    # Units are 16 times the physical amplitude throughout.
    moments = {s: row[:, [i for i in range(n) if (s >> i) & 1]].prod(1).mean() for s in range(1, 1 << n)}
    coeff = np.zeros((1 << n, n+1))
    coeff[0, 0] = 1.
    for mask in range(1, 1 << n):
        first = mask & -mask
        rest = mask ^ first
        coeff[mask] = noise*coeff[rest]
        sub = rest
        while True:
            coeff[mask, 1:] += moments[sub|first]*coeff[rest^sub, :-1]
            if sub == 0:
                break
            sub = (sub-1) & rest
    return coeff[-1]


def example(model, g):
    checks = short_checks(g)
    valid = np.ones(model.n, bool)
    valid[model.positions[:, 0]] = False
    count = valid[model.positions[:, checks]].all(2).sum(1)
    print("Usable weight-7 incidences", count.sum(), "prefixes with one", (count > 0).sum(),
          "nonconstant sites kept", valid[model.positions[:, 1:]].sum(1).min())
    ks = np.arange(1., 321.)
    basis = np.cumprod(np.column_stack((np.ones(len(ks)), ks[:, None]-np.arange(6))), axis=1)
    for p in (0, 5462, 10923):
        at = next(model.positions[p, c] for c in checks if valid[model.positions[p, c]].all())
        c = polynomial(model, at[1:], 256/(200*10**.24))
        v = basis @ c
        rho = model.pattern_energy[p]**3.5/model.p
        b = rho/max(v[0], v[-1]/320)
        gain = 2*b*rho-b*b*v/ks
        assert np.isclose(gain.min(), b*rho, rtol=1e-12, atol=0.) and np.all(gain > 0)
        print("prefix", p, "locations", at, "robust weight", b, "per-user worst gain", gain.min(),
              "K250 total gain", gain[249]*250, "K250 target variance", 250*model.pattern_energy[p]/model.p)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions")
    model = radio.geometry(4601000, 0)
    g = model.code.encode(np.eye(86, dtype=np.uint8)).T
    ranks(model, g)
    example(model, g)
