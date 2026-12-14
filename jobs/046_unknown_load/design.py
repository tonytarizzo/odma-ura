"""Three-class pilot designs. The criterion measures a linear statistic after ideal ordered cancellation."""
import numpy as np
from scipy.optimize import brentq

from radio import GROUP, LEVELS, M, N, P, PolarCode, transfer

D = N-3
SIZES = np.bincount(GROUP)
PCLASS = SIZES/P
PEAK = LEVELS[-1]
F = (M-1)/M
REGION = 682


def continuous(m):
    """Numerical two-atom solution with m+1 freely sized classes, holding lambda fixed for comparison."""
    lam = D/(200*10**.27*249*F)

    def parameters(z):
        v = np.mean(z**np.arange(m+1))
        x = lam/v**m
        t = PEAK*v/x
        w = (v-(1+lam)*t*z**m/PEAK)/(v-z**m)
        p = w*(1-v)/t
        return v, x, t, w, p

    def residual(z):
        v, _, t, w, p = parameters(z)
        return 1-(1-p)*t/m - v*(w+(1-w)*z)

    z = brentq(residual, .5, .95)
    v, x, t, w, p = parameters(z)
    assert 0 < w < 1 and 0 < p < 1
    end = np.array([x, x/z**m])
    fraction = np.arange(m+1)[:, None]/m
    c = np.vstack((lam*(end/lam)**fraction, np.maximum(end, np.sqrt(end*x)/v)))
    proportions = np.r_[np.full(m, (1-p)/m), p]
    powers = np.diff(c, axis=0) @ [w, 1-w]/proportions
    scores = (1-(c[:-1]/c[1:]) @ [w, 1-w])/proportions
    assert np.allclose(scores, t) and np.isclose(powers[-1], PEAK) and np.isclose(proportions @ powers, 1.)
    return t, z, w, p, powers


def solution(db=2.70, k=250, hot=REGION):
    """Two-eigenvalue construction. The certificate for the optimum is specific to the nominal case."""
    lam = D/(200*10**(db/10)*(k-1)*F)
    w = (D-hot)/D
    def spectra(t):
        lo = PEAK/t*(1-PCLASS[2]*t/w)
        hi = (1+lam-w*PEAK/t)/(1-w)
        return np.array([lo, hi])
    def residual(t):
        return np.array([w, 1-w]) @ (1/np.sqrt(spectra(t))) - np.sqrt(np.prod(1-PCLASS[:2]*t)/lam)
    t = brentq(residual, PEAK/(1+lam), 1.25)
    x = spectra(t)
    c = np.sqrt(lam*(1-PCLASS[1]*t)/(1-PCLASS[0]*t))
    stages = np.vstack(([lam, lam], c*np.sqrt(x), x, [PEAK/t, x[1]]))
    mass = np.diff(stages, axis=0)*[w, 1-w]
    energies = mass.sum(1)/PCLASS
    incidences = np.rint(SIZES*(M-1)*mass[:, 1]/mass.sum(1)).astype(int)
    if np.any(mass < 0) or not np.all(np.diff(energies) > 0) or not np.isclose(energies[-1], PEAK):
        raise ValueError("Infeasible two-region design")
    return t, energies, incidences


def _balanced(rng, pool, sizes):
    """Random blocks of disjoint pattern pieces, with row degrees differing by at most one within each pool."""
    if not sizes.sum():
        return
    perm = rng.permutation(pool)
    i = 0
    for count in sizes:
        if i+count <= len(perm):
            yield perm[i:i+count]
            i += count
        else:
            tail = perm[i:]
            i = count-len(tail)
            perm = rng.permutation(pool)
            while np.intersect1d(tail, perm[:i], assume_unique=True).size:
                perm = rng.permutation(pool)
            yield np.r_[tail, perm[:i]]


def geometry(seed, variant, *, target=False):
    if variant not in ("uniform", "powers", "regions", "placement"):
        raise ValueError("Unknown covariance design")
    if target:
        from certificate import COUNTS, LEVELS as exact, SHORT
        if variant != "regions":
            raise ValueError("The 2.437 dB construction uses two regions")
        energy, counts, region = np.asarray(exact, float), COUNTS, SHORT
    else:
        _, energy, counts = solution()
        region = REGION
    rng = np.random.default_rng(seed)
    pool = rng.permutation(np.arange(3, N))
    pos = np.empty((P, M), dtype=int)
    pos[:, 0] = GROUP
    for i, size in enumerate(SIZES):
        totals = np.full(size, M-1)
        if variant in ("regions", "placement") and counts[i]:
            high = np.diff(np.arange(size+1)*counts[i]//size)
            rng.shuffle(high)
            x = list(_balanced(rng, pool[:region], high))
            y = list(_balanced(rng, pool[region:], totals-high))
            pos[GROUP == i, 1:] = [np.sort(np.concatenate(pair)) for pair in zip(x, y, strict=True)]
        else:
            allowed = pool[region:] if variant in ("regions", "placement") else pool
            pos[GROUP == i, 1:] = np.sort(list(_balanced(rng, allowed, totals)), axis=1)
    levels = LEVELS if variant in ("uniform", "placement") else energy
    amp = np.broadcast_to(np.sqrt(levels[GROUP, None]/M), pos.shape)
    return transfer.make_model(PolarCode(86, M, 16, 128), pos, amp, N)


def criterion(model, db=2.70, k=250):
    """Exact normalized mean whitened output SNR for one true template, averaged over that class."""
    assert len(model.groups) == M and model.groups[0].tolist() == [0]
    assert np.array_equal(model.positions[:, 0], GROUP) and np.all(model.positions[:, 1:] >= 3)
    assert np.allclose(model.amplitudes, model.amplitudes[:, :1])
    assert np.isclose(model.pattern_energy.mean(), 1.) and model.pattern_energy.max() <= PEAK+1e-12
    c = np.full(D, D/(200*10**(db/10)*(k-1)*F))
    scores = []
    for i, size in enumerate(SIZES):
        positions = model.positions[GROUP == i, 1:] - 3
        e = model.pattern_energy[GROUP == i]
        assert np.allclose(e, e[0])
        q = np.bincount(positions.ravel(), minlength=D)/(size*(M-1))
        c += D*PCLASS[i]*e[0]*q
        scores.append(e[0]*np.sum(q/c))
    return np.asarray(scores)


if __name__ == "__main__":
    for m in range(2, 6):
        t, z, w, p, powers = continuous(m)
        print(m+1, "classes, t, z, w, p, powers:", t, z, w, p, powers, "feasible:", powers[:-1].max() <= PEAK)
    t, e, incidences = solution()
    print("PSD target, powers and counts:", t, e, incidences, incidences/SIZES)
    for variant in ("uniform", "powers", "placement", "regions"):
        m = geometry(4601000, variant)
        scores = criterion(m)
        threshold = brentq(lambda db: criterion(m, db).min() - PEAK/(1+D/(200*10**.27*249*F)), 2., 4.)
        print(variant, scores, "energy matching the uniform ideal (dB)", threshold)
        if variant == "regions":
            assert 0 < t-scores.min() < .0001
    reference = PEAK/(1+D/(200*10**.27*249*F))
    bank = geometry(4601000, "regions", target=True)
    assert len({row.tobytes() for row in bank.positions[:, 1:]}) == P
    achieved = criterion(bank, db=2.437)
    print("Retuned 487 positions, powers:", np.unique(bank.pattern_energy))
    print("Reference:", reference, "achieved at 2.437 dB:", achieved)
    assert achieved.min() > reference
