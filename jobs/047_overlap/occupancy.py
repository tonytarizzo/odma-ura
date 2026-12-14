"""Check pilot-free class moments and compare overlap with clean-chip dispersion after ideal cancellation."""
import sys

import numpy as np
from scipy.sparse import csr_matrix

from placement import CLASSES, ENERGY, M, N, P, SIZES, START, WIDTH, _shuffle, geometry, strata

OTHERS = 249
NOISE = 1/(200*10**.27)


def moments(model):
    # Distinct Walsh characters give diagonal uncentred second moments. The first chip has nonzero mean.
    assert len(model.groups) == M and model.groups[0].tolist() == [0]
    assert np.array_equal(model.amplitudes, np.broadcast_to(np.sqrt(ENERGY[:, None]/M), model.positions.shape))
    scores, means, seconds = [], [], []
    for c, size in zip(CLASSES, SIZES):
        a = model.amplitudes[c.start, 0]
        means.append(np.bincount(model.positions[c, 0], minlength=N)*a/size)
        seconds.append(np.bincount(model.positions[c].ravel(), minlength=N)*a**2/size)
        weights = SIZES[:len(means), None]/P
        mu = np.sum(weights*means, axis=0)
        d = NOISE + OTHERS*np.sum(weights*seconds, axis=0)
        # Diagonal of the inverse centred nuisance covariance, including thermal noise.
        denom = 1 - OTHERS*np.sum(mu**2/d)
        assert denom > 0
        inverse = 1/d + OTHERS*(mu/d)**2/denom
        scores.append(OTHERS/N*np.sum(seconds[-1]*inverse))
    return np.array(means), np.array(seconds), np.array(scores)


def dispersion(pos, stage):
    """Exact moments conditional on a uniform sample of 64 tags. A stronger interferer has zero contribution."""
    c = CLASSES[stage]
    data = pos[:c.stop, 1:]
    tags = np.random.default_rng(471+stage).choice(np.arange(c.start, c.stop), 64, replace=False)
    indptr = (M-1)*np.arange(len(data)+1)
    incidence = csr_matrix((np.ones(data.size, dtype=np.int16), data.ravel(), indptr), shape=(len(data), N)).tocsc()
    rows = []
    for tag in tags:
        b = incidence[:, data[tag]]
        h = (b.T @ b).toarray()
        d = np.diag(h)
        # For one distinct rival in the remaining population, exclude the self intersection.
        first = (d.sum()-(M-1))/(len(data)-1)
        second = (h.sum()-(M-1)**2)/(len(data)-1)
        q = 1-(d[:, None]+d[None, :])/P
        clear = (q+h/P)**OTHERS
        # Convexity gives a nonnegative remainder above the secant at integer codegrees 0 and 1.
        base = q**OTHERS
        remainder = clear - base - h*((q+1/P)**OTHERS-base)
        np.fill_diagonal(remainder, 0.)
        assert remainder.min() >= -1e-12
        rows.append([first, second, clear.trace(), clear.sum(), remainder.sum()])
    mean, second, clean, square, extra = np.mean(rows, axis=0)
    return mean, np.sqrt(second-mean**2), clean, np.sqrt(square-clean**2), extra


def verify_trade(seed, aligned, complement):
    """Prove equal labeled pair intersections by checking every mask in every stratum."""
    public = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    for j in (0, M-1):
        _shuffle(public, WIDTH[j])
    inverse = np.argsort(public.permutation(N))
    x, y = (np.sort(inverse[p], axis=1) for p in (aligned, complement))
    assert np.array_equal(x[:, [0, 1, 2, -1]], y[:, [0, 1, 2, -1]])
    for j in range(3, M-1, 4):
        width = WIDTH[j]
        index = np.empty(4*width, dtype=int)
        for i, (sites, _) in enumerate(strata(width)):
            index[sites] = 8*i + np.arange(len(sites))
        a, b = (index[p[:, j:j+4]-START[j]] for p in (x, y))
        # Different strata never meet. Inside a stratum, two 2-subsets of four sites
        # have the same intersection as their complements, including identical masks.
        assert np.all(a//8 == a[:, :1]//8) and np.array_equal(a//8, b//8)
        assert np.array_equal(a[:, :2], b[:, :2])
        paired = a[:, 3] % 8 >= 4
        assert np.array_equal(a[~paired], b[~paired])
        assert np.array_equal(a[paired, 2:], a[paired, :2]+4)
        union = np.sort(np.c_[a[paired, 2:], b[paired, 2:]], axis=1)
        assert np.array_equal(union, 8*(a[paired, :1]//8) + np.arange(4, 8))


def expected_gap():
    """Exact aligned minus complement variance, averaged over independent random block permutations."""
    gap = np.zeros(3)
    for width in WIDTH[3:-1:4]:
        for sites, t in strata(width):
            if len(sites) < 8:
                continue
            d = t.sum(axis=1)

            def term(h):
                return h*(1-(2*d-h).cumsum()/P)**OTHERS

            # Cross-block terms match in expectation. Within one stratum only the cross-half
            # pairs differ, by a third mixed difference over the three complementary edge pairs.
            gap += 8*(term(d)+sum(term(h)-term(d-h) for h in t.T))/SIZES
    assert np.all(gap > 0)
    return gap


def check(seed):
    print("design, tag class, normalized score, distinct data overlap mean/SD, clean data mean/SD, codegree remainder")
    for arm in ("independent", "affine", "split", "bundled", "aligned", "complement"):
        model = geometry(seed, arm)
        pos = model.positions
        ordered = np.sort(pos, axis=1)
        assert np.all(np.diff(ordered, axis=1) > 0) and len({r.tobytes() for r in ordered}) == P
        mu, second, scores = moments(model)
        if arm == "independent":
            controls = pos[:, 0].copy(), mu, second, scores
        elif arm == "aligned":
            aligned = pos
        elif arm == "complement":
            verify_trade(seed, aligned, pos)
        for observed, expected in zip((pos[:, 0], mu, second, scores), controls, strict=True):
            np.testing.assert_array_equal(observed, expected)
        for stage in (0, 1, 2):
            print(arm, stage, np.round([scores[stage], *dispersion(pos, stage)], 5))
    print("Expected aligned minus complement clean-chip variance by stage", expected_gap())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    check(int(sys.argv[1]) if len(sys.argv) > 1 else 470987654)
