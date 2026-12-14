"""Finite SIC with persistent packet thresholds and random public power classes.

This scalar surrogate removes every eligible packet perfectly. It models neither placement discovery nor
wrong cancellations. The time index t is total *integer residual power*, not a cancellation round.
"""
import argparse

import numpy as np
from scipy.special import gammaln, logit, ndtr, xlogy


def marks(k, db, p, weights, a=.006, energy=None, unit=None):
    """Job 049 surrogate, holding the K=250 per-rival coefficient fixed. For nonlattice powers,
    use min/max energy-to-weight ratio as unit to bound other-user interference from below/above.
    """
    b = 1/(p@weights) if unit is None else unit
    if energy is None:
        energy = b*weights
    t = np.arange(1+k*max(weights))[:, None]
    interference = 1.28*10**(-db/10) + a*b*(t-weights)
    return p*ndtr(np.log(np.maximum(.67*interference/energy, 1.e-300))/.19)


def boundary(k, w, q):
    """Unconditional P(N_t=n,S_t=t) for each integer t and count n, by enumerating class compositions."""
    if len(w) != 3:
        raise ValueError("This implementation enumerates three-class compositions")
    logfac = gammaln(np.arange(k+1)+1.)
    out = np.zeros((len(q), k+1))
    rest = 1.-q.sum(1)
    for a in range(k+1):
        b, end = np.triu_indices(k-a+1)
        c, n = end-b, a+end
        t = a*w[0]+b*w[1]+c*w[2]
        lp = logfac[k]-logfac[a]-logfac[b]-logfac[c]-logfac[k-n]
        lp += xlogy(a, q[t, 0])+xlogy(b, q[t, 1])+xlogy(c, q[t, 2])+xlogy(k-n, rest[t])
        np.add.at(out, (t, n), np.exp(lp))
    return out


def law(k, w, q, band=None, jumps=None):
    """PMF of the missed count, exact if band and jumps are None.

    q[t,j] is the joint probability of type j and blocked at hypothetical mass t, including self.
    At each step condition only on count n and total integer weight s of marks already seen.
    band and jumps drop entire paths, so the PMF deficit bounds all event-probability errors before
    rounding. Boundary contacts without any subsequent contact partition the sample space.
    """
    w, q = np.asarray(w), np.asarray(q, float)
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Expected a positive integer load")
    if jumps is not None and (not isinstance(jumps, (int, np.integer)) or not 0 <= jumps <= k):
        raise ValueError("Expected 0 <= jumps <= k")
    if band is not None and not 0 <= band < np.inf:
        raise ValueError("Expected a finite nonnegative band")
    if w.shape != (3,) or w.dtype.kind not in "iu" or not 0 < w[0] < w[1] < w[2]:
        raise ValueError("Expected three strictly increasing positive integer weights")
    w = w.astype(int)
    T = k*w[-1]
    if (q.shape != (T+1, len(w)) or not np.isfinite(q).all() or np.any(q < 0)
            or np.any(q.sum(1) > 1) or np.any(np.diff(q, axis=0) < 0)):
        raise ValueError("Invalid marked CDF")
    bnd = boundary(k, w, q)
    # Center the mass coordinate at s = n*w[1] to keep the state array compact.
    z, delta = q.sum(1), w-w[1]
    n0, n1 = np.zeros_like(z, dtype=int), np.full(len(z), k)
    if band is not None:
        width = band*np.sqrt(k*z*(1-z))+5
        n0 = np.maximum(n0, np.floor(k*z-width).astype(int))
        n1 = np.minimum(n1, np.ceil(k*z+width).astype(int))
    u0, u1 = delta[0]*n1, delta[-1]*n1
    if band is not None:
        p = q/np.where(z > 0, z, 1.)[:, None]
        mu = p@delta
        width = band*np.sqrt(n1*np.maximum(0., p@(delta**2)-mu**2))+5*(delta[-1]-delta[0])
        u0 = np.maximum(u0, np.floor(np.minimum(mu*n0, mu*n1)-width).astype(int))
        u1 = np.minimum(u1, np.ceil(np.maximum(mu*n0, mu*n1)+width).astype(int))

    jump = k if jumps is None else jumps
    h = np.arange(jump+1)
    count = np.arange(k+1)
    logfac = gammaln(count+1)
    m = k-count[:, None]
    logc = logfac[m]-logfac[h]-gammaln(m-h+1)
    out = np.zeros(k+1)
    for t in range(T, -1, -1):
        ni, ui = n0[t], u0[t]
        n, u = n1[t]-ni+1, u1[t]-ui+1
        if t == T:
            b = np.ones((n, u))
        else:
            # Conditional multinomial on K-n unmarked packets. Factor into a binomial number
            # of new arrivals and a convolution of their conditional type weights.
            change = q[t+1]-q[t]
            step = change.sum()
            precision = min(jump, k-ni) if step else 0
            # The CDF checks guarantee rate <= 1 in exact arithmetic. At the last atom the
            # two sums can round differently.
            rate = min(1., step/(1-z[t])) if z[t] < 1. else 0.
            hv = h[:precision+1]
            keep = m[ni:ni+n]-hv
            prob = np.exp(logc[ni:ni+n, :precision+1]+xlogy(hv, rate)+xlogy(np.maximum(0, keep), 1-rate))
            order = change/step if step else change
            lo, hi = ui+precision*delta[0], u1[t]+precision*delta[-1]
            x = np.zeros((n+precision, hi-lo+1))
            i0, i1 = max(ni, n0[t+1]), min(ni+n+precision, n1[t+1]+1)
            j0, j1 = max(lo, u0[t+1]), min(hi+1, u1[t+1]+1)
            if i1 > i0 and j1 > j0:
                x[i0-ni:i1-ni, j0-lo:j1-lo] = b[i0-n0[t+1]:i1-n0[t+1], j0-u0[t+1]:j1-u0[t+1]]
            b = prob[:, :1]*x[:n, ui-lo:ui-lo+u]
            gap = delta[-1]-delta[0]
            for j in range(1, precision+1):
                x = order[0]*x[1:, :-gap]+order[1]*x[1:, -delta[0]:-delta[-1]]+order[2]*x[1:, gap:]
                left = -(precision-j)*delta[0]
                b += prob[:, j:j+1]*x[:n, left:left+u]
        site = t-ui-w[1]*count[ni:ni+n]
        i = np.flatnonzero((site >= 0) & (site < u))
        out[ni+i] += bnd[t, ni+i]*b[i, site[i]]
        b[np.arange(u) >= site[:, None]] = 0.
    return out


# 4:6:9 at exactly the powers used in the lattice trial. The feasible population vector is
# (3j, 30036-5j, 2732+2j) for an integer j. The convex segment also includes fractional populations.
WEIGHTS = np.array([4, 6, 9])
END = 30036/5
NODES = {250: 2.50, 320: 3.50}


def split(j):
    return np.array([3*j, 30036-5*j, 2732+2*j])/32768


def risk(k, j, band=5.5, jumps=10):
    q = marks(k, NODES[k], split(j), WEIGHTS)
    pmf = law(k, WEIGHTS, q, band, jumps)
    mean, lost = pmf@np.arange(k+1)/k, 1.-pmf.sum()
    if not -1.e-10 <= lost < 1.e-4:
        raise ArithmeticError(f"Excess probability error {lost}")
    return mean, lost, pmf[(k+1)//2:].sum()


def lower_envelope(k, values, grid):
    """Bernstein log-convexity. Each entry in values gives j, lower risk, upper risk.

    For x = logit(j/END), G(x) = log(risk) + k*log(1+exp(x)) is convex with slopes in [0,k].
    Extrapolate secants to each side of a sample. After removing the normalizer each such bound
    is log-concave in j (also across the join), so either endpoint gives the interval minimum.
    """
    y = grid/END
    clean = {j: (np.log(lo)-k*np.log1p(-j/END), np.log(hi)-k*np.log1p(-j/END))
             for j, lo, hi in values if 0 < j < END}
    rows = []
    for j, lo, hi in values:
        if j == 0 or j == END:
            rows.append(lo*(y if j == END else 1-y)**k)
            continue
        p, g = j/END, clean[j][0]
        slopes = {r: (g-upper)/(logit(p)-logit(r/END)) for r, (_, upper) in clean.items() if r != j}
        left = max([0.] + [m for r, m in slopes.items() if r < j])
        right = min([float(k)] + [m for r, m in slopes.items() if r > j])
        if left > right:
            raise ArithmeticError("Inconsistent log-convex risk estimates")
        m = np.where(y < p, right, left)
        rows.append(lo*np.exp(xlogy(m, y/p)+xlogy(k-m, (1-y)/(1-p))))
    curves = np.array(rows)
    return curves.max(0), np.minimum(curves[:, :-1], curves[:, 1:]).max(0)


def certify():
    """Certify the best integer population split, plus a lower bound over the entire continuous segment."""
    records = {k: {} for k in NODES}
    pad = 1.e-8  # additional numerical slack, not interval arithmetic
    grid = np.r_[np.arange(END), END]

    def probe(k, j):
        if j in records[k]:
            return
        mean, lost, severe = risk(k, j)
        print(k, j, mean, lost, severe, flush=True)
        records[k][j] = (mean-pad, mean+lost+pad)

    # Start near the preliminary simulation crossing and include two separate feasible designs.
    for k in NODES:
        for j in (3867, 3868, 3320 if k == 250 else 4460):
            probe(k, j)
    probe(250, END)
    probe(320, 0)
    while True:
        common = set.intersection(*(set(table) for table in records.values()))-{END}
        best, candidate = min((max(t[j][1] for t in records.values()), j) for j in common)
        rows = [lower_envelope(k, [(j, *risks) for j, risks in table.items()], grid)
                for k, table in records.items()]
        lower, intervals = [np.maximum.reduce(a) for a in zip(*rows)]
        untested = np.flatnonzero((lower[:-1] <= best) & (grid[:-1] != candidate))
        if not len(untested):
            others = np.delete(lower[:-1], candidate)
            print("Number of risk calculations", sum(map(len, records.values())))
            print("j and populations", candidate, split(candidate)*32768)
            print("Discrete lower and upper, all others lower", lower[candidate], best, others.min())
            print("Continuous lower", intervals.min())
            return
        gaps = np.split(untested, np.flatnonzero(np.diff(untested) != 1)+1)
        span = max(gaps, key=len)
        j = int(span[len(span)//2])
        options = [k for k, table in records.items() if j not in table]
        if not options:
            raise ArithmeticError(f"Need tighter risk bounds at {j}")
        prefer = 320 if j < candidate else 250
        probe(prefer if prefer in options else options[0], j)


def controls():
    """Compare Job 045/048 powers and Job 049 bridge, allowing for the exact middle-class normalization."""
    p = np.array([10924, 10922, 10922])/32768
    w, v = np.array([16, 23, 36]), np.array([23, 31, 46])
    e = np.array([.69, (1-.69*p[0]-1.38*p[2])/p[1], 1.38])
    for k, db in (*NODES.items(), (300, 3.), (250, 2.15)):
        for key, weights, energy, unit in [('045', w, None, None), ('049 lower', v, e, min(e/v)), ('049 upper', v, e, max(e/v))]:
            q = marks(k, db, p, weights, energy=energy, unit=unit)
            pmf = law(k, weights, q, band=5, jumps=7)
            print(k, db, key, pmf@np.arange(k+1)/k, 1.-pmf.sum(), pmf[(k+1)//2:].sum(), flush=True)


def check():
    """Exhaustively peel every ordered triple with discrete marks, including ties and permanently absent marks."""
    w = np.array([1, 2, 4])
    t = np.array([0, 2, 2, 4, 5, 7, 9, 11, 12, 13])
    j = np.array([0, 1, 2, 0, 2, 1, 1, 2, 0, 0])
    ix = np.indices((len(t),)*3).reshape(3, -1)
    for remaining in [0., .125, 1.]:
        prob = np.r_[np.full(9, (1-remaining)/9), remaining]
        q = np.zeros((13, 3))
        np.add.at(q, (t[:-1], j[:-1]), prob[:-1])
        q = q.cumsum(0)
        live = np.ones_like(ix, bool)
        for _ in range(3):
            live &= t[ix] <= (w[j[ix]]*live).sum(0)
        truth = np.bincount(live.sum(0), weights=prob[ix].prod(0), minlength=4)
        np.testing.assert_allclose(law(3, w, q), truth, rtol=0, atol=2.e-14)
        if np.any(law(3, w, q, jumps=1) > truth+2.e-14):
            raise ArithmeticError('Truncation increased probability')
    for marks0, options in [(q, {'jumps': 4}), (q, {'jumps': -1}), (q, {'band': np.nan}), (q+np.nan, {})]:
        try:
            law(3, w, marks0, **options)
        except ValueError:
            continue
        raise AssertionError(f'Invalid arguments accepted: {options}')
    # A nonmonotone Bernstein risk with known closed form, tested with inexact input values.
    def loss(y):
        return .1+.3*(1-y)**9+.6*y**9+.2*(1-.9*y)**9

    y = np.linspace(0, 1, 81)
    values = [(u*END, loss(u)-1.e-8, loss(u)+2.e-8) for u in y[::10]]
    points, intervals = lower_envelope(9, values, y*END)
    if np.any(points > loss(y)) or np.any(intervals > loss((y[:-1]+y[1:])/2)):
        raise ArithmeticError('Invalid Bernstein lower bound')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--certify', action='store_true', help='Optimize the two-load risk over the 4:6:9 split')
    parser.add_argument('--controls', action='store_true', help='Evaluate the 045 and 049 scalar controls')
    args = parser.parse_args()
    check()
    if args.certify:
        certify()
    if args.controls:
        controls()
