"""Packet power design in a finite-population scalar SIC proxy, calibrated from 048 and isolated AWGN.

Each report has a fixed random SNR requirement throughout its frame. In chip units the thermal variance is
1.28*10**(-db/10) and every other unresolved report contributes alpha*energy/K. Successful cancellations are perfect.
The proxy omits support discovery and false accepts. Use full receiver trials to assess the selected waveform.
"""
import argparse
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln, ndtr, ndtri, rel_entr, xlogy

MEDIAN, SPREAD = .67, .19


def calibrate():
    """Fit the marginal CDF of successful isolated CRC-polar queries. All-zero tag by channel/code symmetry."""
    from waveforms import paired
    paired.fast_scl.install()
    code = paired.radio.PolarCode(86, 256, 16, 128)
    snrs = np.arange(.32, 1.13, .05)
    z = np.random.default_rng(491101).standard_normal((1100, 256))
    success = []
    for g in snrs:
        llr = 2*(g+np.sqrt(g)*z)
        raw = np.array([len(c) > 0 and not c[0].any() for c, _ in map(code.decode_list, llr)])
        blank = llr.sum(1)/2-128*g
        guard = 100*np.log(2)-np.log(np.array([250, 16]))
        success.append(np.column_stack((raw, raw[:, None] & (blank[:, None] >= guard))))
    success = np.stack(success)
    for name, arm in zip(("raw", "h250", "h16"), success.transpose(2, 0, 1), strict=True):
        residual = lambda v: ndtr(np.log(snrs/v[0])/v[1])-arm.mean(1)
        fit = least_squares(residual, [.63, .22])
        print(name, "median, log SD, max CDF error, reversals", fit.x, np.abs(fit.fun).max(), (arm[:-1] & ~arm[1:]).sum())


def panel(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.random((n, 250))
    return u, np.exp(-SPREAD*rng.standard_normal(u.shape))/MEDIAN


def margins(e, inv, alpha):
    """One row per frame. Count margins at or below the thermal variance to obtain the terminal loss."""
    a = alpha/e.shape[1]
    t = e*(inv+a)
    order = np.argsort(t, axis=1)
    b = np.take_along_axis(t, order, axis=1)-a*np.cumsum(np.take_along_axis(e, order, axis=1), axis=1)
    return np.minimum.accumulate(b[:, ::-1], axis=1)


def candidates():
    for lo in range(4, 10):
        for hi in range(4, 9):
            if lo+hi > 14:
                continue
            p = np.array([lo, 16-lo-hi, hi])/16
            for weak in np.arange(.60, .825, .025):
                for high in (1.24, 1.28, 1.32, 1.36, 1.40, 1.44):
                    mid = (1-p[0]*weak-p[2]*high)/p[1]
                    if weak+.08 < mid < high-.08:
                        yield p, np.array([weak, mid, high])
    for lo in range(5, 12):
        p = np.array([lo, 16-lo])/16
        for weak in np.arange(.60, .90, .025):
            high = (1-p[0]*weak)/p[1]
            if high <= 1.44:
                yield p, np.array([weak, high])
    for weak in np.arange(.58, .76, .02):
        for high in (1.30, 1.34, 1.38, 1.42, 1.44):
            if 2*weak+high < 3:
                yield np.ones(3)/3, np.array([weak, 3-weak-high, high])


def crossing(draw, p, energy, alpha):
    u, inv = draw
    e = energy[np.searchsorted(np.cumsum(p)[:-1], u)]
    cutoff = np.quantile(margins(e, inv, alpha), .05)
    return 10*np.log10(1.28/cutoff) if cutoff > 0 else np.inf


def severe(p, energy, dbs):
    thermal = 1.28*10**(-np.array(dbs)/10)
    count = np.zeros(len(dbs), dtype=int)
    for seed in range(491105, 491169):
        u, inv = panel(1024, seed)
        e = energy[np.searchsorted(np.cumsum(p)[:-1], u)]
        # The reversed margins are nonincreasing. Half the reports are missed iff entry 125 passes.
        count += (margins(e, inv, 1.5)[:, 125, None] <= thermal).sum(0)
    return count


def tail(k, r, db, p, energy, alpha=1.5):
    """Finite bounds for at least r misses in a three-class proxy. Enumerate types in chunks.

    For a type c, t_c is thermal plus the interference of c. The event of exactly c threshold marks below
    t_c guarantees a blocked subset. At a fixed t, count all disjoint marks with mass at least (t-thermal)/a
    for a lower bound. A terminal c cannot admit any single additional blocked mark. A necessary
    condition is T_i > t_c + a*e_i on all remaining reports. Sum this tightened upper bound over c.
    """
    if len(p) != 3 or not 1 <= r <= k:
        raise ValueError("Expected three classes and 1 <= r <= K")
    thermal, a = 1.28*10**(-db/10), alpha/k
    logfac = gammaln(np.arange(k+1)+1.)
    lower, upper, rate, mass = 0., 0., np.inf, 0.
    for fixed in (False, True):
        for h in range(k+1):
            i, j = np.triu_indices(k-h+1)
            c = np.column_stack((i, j-i, np.full_like(i, h), k-h-j))
            c = c[c[:, 3] <= k-r]
            total = c[:, :3] @ energy
            if fixed:
                c = c[total >= mass]
            # Leave numerical slack in the lower-bound mass test at ties between energy sums.
            t = thermal+a*mass-1e-10 if fixed else thermal+a*total[:, None]
            with np.errstate(divide="ignore"):
                z = np.atleast_2d(np.log(np.maximum(t/energy-a, 0.)*MEDIAN)/SPREAD)
            q = np.column_stack((p*ndtr(z), ndtr(-z) @ p))
            if fixed:
                lower += np.exp(logfac[k]-logfac[c].sum(1)+xlogy(c, q).sum(1)).sum()
            else:
                kl = rel_entr(c/k, q).sum(1)
                idx = kl.argmin()
                if kl[idx] < rate:
                    rate, mass = kl[idx], total[idx]
                q[:, 3] = ndtr(-np.log(t*MEDIAN/energy)/SPREAD) @ p
                upper += np.exp(logfac[k]-logfac[c].sum(1)+xlogy(c, q).sum(1)).sum()
    return lower, min(1., upper), rate


def exact_four(db, p, energy, alpha=1.5):
    """Integrate the independent tolerance intervals for every class assignment, applying parallel SIC."""
    thermal, a = 1.28*10**(-db/10), alpha/4
    loss = np.zeros(5)
    sets = np.array(list(product(range(2), repeat=3)))
    for labels in product(range(3), repeat=4):
        e = energy[list(labels)]
        bounds = thermal+a*np.stack([sets @ np.delete(e, i) for i in range(4)])
        bounds = np.sort(bounds, axis=1)
        cdf = ndtr(np.log(MEDIAN*bounds/e[:, None])/SPREAD)
        probs = np.diff(cdf, axis=1, prepend=0., append=1.)
        weights = np.prod(np.broadcast_arrays(*np.ix_(*probs)), axis=0).ravel()
        tolerances = np.column_stack([bounds, bounds[:, -1]+1.])
        x = np.stack(np.broadcast_arrays(*np.ix_(*tolerances)), axis=-1).reshape(-1, 4)
        remaining = np.broadcast_to(e, x.shape)
        for _ in range(4):
            signal = thermal+a*(remaining.sum(1, keepdims=True)-remaining)
            remaining = remaining*(x <= signal+1e-12)
        loss += np.prod(p[list(labels)])*np.bincount((remaining > 0).sum(1), weights, minlength=5)
    np.testing.assert_allclose(loss.sum(), 1., atol=1e-12)
    return loss


def check():
    """Cross-check the rank formula against repeated simultaneous cancellation on the same samples."""
    u, inv = panel(100, 491104)
    power, p = np.array([.7, 1.06, 1.32]), np.array([7/16, 3/16, 6/16])
    e = power[np.searchsorted(np.cumsum(p)[:-1], u)]
    for alpha in (1., 1.5, 2.):
        b = margins(e, inv, alpha)
        for db in (1., 2.4, 3.5, 6.):
            thermal = 1.28*10**(-db/10)
            remaining = e.copy()
            while True:
                remove = (remaining > 0) & (e*inv > thermal+alpha/250*(remaining.sum(1, keepdims=True)-remaining))
                if not remove.any():
                    break
                remaining[remove] = 0.
            np.testing.assert_array_equal(np.count_nonzero(remaining, axis=1), (b <= thermal).sum(1))
    for db in (1., 2.4, 5.):
        loss = exact_four(db, p, power)
        for r in range(1, 5):
            lo, hi, _ = tail(4, r, db, p, power)
            if not lo-1e-12 <= loss[r:].sum() <= hi+1e-12:
                raise ArithmeticError("Tail bounds failed the exact four-user check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--tails", action="store_true")
    args = parser.parse_args()
    check()
    if args.calibrate:
        calibrate()
    for hits, n, e in ((3374, 7803, 1.44), (122, 7041, .92)):
        g = MEDIAN*np.exp(SPREAD*ndtri(hits/n))
        print("Effective alpha using 048 common first hits", hits, 250/249*(e/g-1.28*10**(-.24)))
    if args.screen:
        draw = panel(512, 491102)
        pool = list(candidates())
        results = [crossing(draw, p, e, 1.5) for p, e in pool]
        print(len(pool), "candidates, best proxy dB", min(results), *pool[np.argmin(results)])
    from waveforms import powers
    draw = panel(4096, 491103)
    for name in ("base", "lift", "stair", "few", "many", "flow", "tilt"):
        energy, counts = np.unique(powers(name), return_counts=True)
        p = counts/counts.sum()
        print(name, "proxy dB for alpha 1.4, 1.5, 1.6", np.round([crossing(draw, p, energy, a) for a in (1.4, 1.5, 1.6)], 4))
        if args.tails and name in ("base", "flow", "stair", "tilt"):
            dbs = (2.20, 2.30, 2.40, 2.70)
            for db, count in zip(dbs, severe(p, energy, dbs), strict=True):
                print(name, db, "severe out of 65536, lower, upper, type exponent", count, *tail(250, 125, db, p, energy))
