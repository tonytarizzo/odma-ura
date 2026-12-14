"""A finite pilot design with unchanged class covariances and a binary-testing obstruction."""

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from design import GROUP, M, N, P, REGION, SIZES, criterion, geometry, solution, transfer
from sparse import ALPHA, SCAN, threshold

PAIRS = 2400


def rewire(model):
    """Preserve the physical column counts of each class in the two-region construction."""
    pos = model.positions.copy()
    counts = np.array([np.bincount(pos[GROUP == i, 1:].ravel(), minlength=N) for i in range(3)])
    hot = np.flatnonzero((counts[2] == 0) & (counts[0] > 0))
    cold = np.flatnonzero(counts[2] > 0)
    assert len(hot) == REGION
    # Adjacent alternatives preserve the sign index of every shared chip after sorting.
    a = cold[cold % 2 == 0]
    a = a[counts[2, a+1] > 0][:512]
    alternatives = np.column_stack((a, a+1)).ravel()
    pool = np.setdiff1d(cold, alternatives)
    for i, h in enumerate([17, 30, 0]):
        x = hot[np.arange(PAIRS*h).reshape(PAIRS, h) % len(hot)]
        y = pool[np.arange(PAIRS*(M-2-h)).reshape(PAIRS, M-2-h) % len(pool)]
        paired = np.column_stack((np.repeat(np.column_stack((x, y)), 2, axis=0), np.resize(alternatives, 2*PAIRS)))
        # Consecutive copies of a column go to distinct remaining rows.
        left = counts[i] - np.bincount(paired.ravel(), minlength=N)
        remaining = SIZES[i] - 2*PAIRS
        assert 0 <= left.min() <= left.max() <= remaining
        others = np.repeat(np.arange(N), left).reshape(M-1, remaining).T
        rows = np.sort(np.vstack((paired, others)), axis=1)
        assert np.all(np.diff(rows, axis=1) > 0)
        assert np.all(np.count_nonzero(rows[:2*PAIRS:2] != rows[1:2*PAIRS:2], axis=1) == 1)
        assert np.array_equal(np.bincount(rows.ravel(), minlength=N), counts[i])
        pos[GROUP == i, 1:] = rows
    assert len({row.tobytes() for row in pos[:, 1:]}) == P
    amp = np.broadcast_to(model.amplitudes[:, :1], pos.shape)
    assert np.array_equal(amp, model.amplitudes)
    return transfer.make_model(model.code, pos, amp, N)


def lower_bound(energies, db, eta, k=250, false_limit=.02):
    """Charge one missed copy and eta for reporting the mate of each uncollided true twin."""
    variance = 1/(200*10**(db/10))
    distance = np.sqrt(2*energies/(M*variance))
    miss = ndtr(np.log(eta)/distance - distance/2)
    mate = ndtr(-np.log(eta)/distance - distance/2)
    # Floor the no-other-member probability conservatively below its Bernoulli union bound.
    isolated = np.nextafter(1 - (k-1)*2.**-99, 0.)
    return isolated*(2*PAIRS/P)*(miss + eta*mate).sum() - 2*eta*false_limit


def sparse_bound(model):
    """Idle and singleton risks of the blind sparse branch at 7 dB, including routing and additional emissions."""
    def incidence(x):
        return csr_matrix((np.ones(x.size, np.int16), x.ravel(), np.arange(P+1)*x.shape[1]), shape=(P, N))

    def polar(z):
        if len(z) == 1:
            return z
        a, b = np.split(z, 2)
        return np.r_[polar(a+b-a*b), polar(a*b)]

    pos = model.positions[:, 1:]
    prefix, all_chips = incidence(pos[:, :128]), incidence(pos).T.tocsr()
    separation = 128
    for start in range(0, P, 64):
        overlap = (prefix[start:start+64] @ all_chips).toarray()
        np.fill_diagonal(overlap[:, start:], 0)
        separation = min(separation, 128-int(overlap.max()))
    assert separation >= 116
    w, s, rho = M-1, .2, model.amplitudes[:, 1:].min()**2 * 200 * 10**.7
    idle = 2*ALPHA
    reject = np.exp(s*SCAN - w*np.log1p(2*s)/2 - w*s*rho/(1+2*s))
    rival = (P-1)*np.exp(separation*(-.5*np.log1p(-4*s*s) - rho*s/(1+2*s)))
    # Erase the pilot. The SC genie-prefix error bound holds for every fixed CRC-valid input by symmetry.
    sc = polar(np.r_[1., np.full(w, np.exp(-rho/2))])[model.code.information].sum()
    miss = ALPHA+reject+rival+sc
    assert idle <= .0002 and miss < .002034 and miss+ALPHA < .002134
    print("Blind at 7 dB, route and scan cutoffs:", threshold(1/(200*10**.7)), SCAN)
    print("Separation, idle, singleton miss and false bounds:", separation, idle, miss, miss+ALPHA)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The construction check requires Python assertions")
    optimum, energies, _ = solution()
    base = geometry(4601000, "regions")
    twins = rewire(base)
    scores = criterion(twins)
    assert np.array_equal(scores, criterion(base))
    assert 0 < optimum-scores.min() < .00003
    assert np.allclose(twins.amplitudes, np.sqrt(energies[GROUP, None]/M))
    print("Distinct masks, twin pairs and whitened scores:", P, 3*PAIRS, scores)
    print("Miss-fraction lower bound at 2.70 dB for at most 2% false fraction:", lower_bound(energies, 2.7, 4))
    print("K250 miss-fraction lower bound at 3.30 dB with 2% false:", lower_bound(energies, 3.3, 4))
    print("Necessary energy for 5% misses, 2% false (dB):", brentq(lambda d: lower_bound(energies, d, 1)-.05, 2., 12.))
    sparse_bound(base)
    print("K1 twin miss-fraction lower bound at 7 dB with 2% false:", lower_bound(energies, 7., 1, k=1))
