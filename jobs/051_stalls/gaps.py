"""Independent finite-alphabet tests. The checker does not implement or rely on the reflection map."""
from collections import Counter, defaultdict
from itertools import accumulate, combinations, combinations_with_replacement, product

import numpy as np
from scipy.special import logsumexp, ndtr

from ordered import project
from receiver import power


def gaps(alphabets):
    return sorted({j-i for alpha in alphabets for i, j in combinations(sorted(set(alpha)), 2)}, reverse=True)


def witness(alphabets, shift):
    """Return two-point gaps for a missing reflection, or None for a divisibility chain. Integer units."""
    d = gaps(alphabets)
    for b in d:
        if shift % b:
            return [b]*(shift//b+1)
    for b, c in zip(d, d[1:]):
        if b % c:
            return [b]*(shift//b-1)+[c]*(b//c+1)
    return None


def coefficients(alphabets, shift):
    """Expand all 2x2 minors in *independent* atom probabilities. Account for unordered monomial coincidences."""
    totals = defaultdict(list)
    for state in product(*alphabets):
        totals[sum(state)].append(state)
    sites = sorted(set(totals) | {i+shift for i in totals})
    count = 0
    for x, y in combinations(sites, 2):
        terms = Counter()
        for s, t, sign in [(x, y-shift, 1), (x-shift, y, -1)]:
            for u in totals.get(s, ()):
                for v in totals.get(t, ()):
                    key = tuple((min(a, b), max(a, b)) for a, b in zip(u, v))
                    terms[key] += sign
        assert all(c >= 0 for c in terms.values()), (alphabets, x, y)
        count += 1
    return count


def brute():
    # Separate integer coefficient test of sufficiency, with repetitions and nonidentical product priors.
    families = [[(0, d), (0, d, 2*d)] for d in (1, 2, 4)]
    choices = [a for f in families for a in f]
    cases = minors = 0
    for length in range(1, 6):
        for channels in combinations_with_replacement(choices, length):
            cases += 1
            minors += coefficients(channels, 8)
    # Cross-check necessity without using the witness generator to choose the bad multiset.
    tested = bad = 0
    for shift in range(1, 13):
        for levels in [a for n in range(1, 4) for a in combinations(range(1, 9), n)]:
            tested += 1
            w = witness([(0, a) for a in levels], shift)
            if w is not None:
                bad += 1
                assert max(w) in levels and set(w) <= set(levels) and sum(w) > shift
                assert shift not in {sum(x) for x in product(*[(0, a) for a in w])}
            # All reachable subset sums of an inclusion-minimal strictly crossing packet.
            def missing(total, sums, first):
                if total >= shift:
                    return shift not in sums
                return any(missing(total+d, sums | {v+d for v in sums}, i) for i, d in enumerate(levels) if i >= first)
            assert missing(0, {0}, 0) == (w is not None)
    print("Coefficient cases/minors", cases, minors, "alphabets checked/bad", tested, bad)


def obstruction(alphabets, shift):
    """Select one gap per rival or ignore it. A descending prefix strictly overshooting the shift is a witness."""
    for choices in product(*[[0]+gaps([a]) for a in alphabets]):
        seq = sorted(filter(bool, choices), reverse=True)
        for i, total in enumerate(accumulate(seq)):
            if total == shift:
                break
            if total > shift:
                return seq[:i+1]
    return None


def finite():
    # Independent finite check: subset support, walks allowing both signs, and full atom polynomials.
    tested = passed = 0
    for n in range(1, 8):
        for a in combinations_with_replacement(range(1, 7), n):
            for d in range(1, 11):
                tested += 1
                w = obstruction([(0, b) for b in a], d)
                if w:
                    assert sum(w) > d and all(sum(x) != d for x in product(*[(0, v) for v in w]))
                    continue
                passed += 1
                for v in product(*[(-b, b) for b in a[::-1]]):
                    assert sum(v) <= d or d in accumulate(v)
    print("Binary schedules tested/ordered", tested, passed)
    families = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 1, 2, 4)]
    good = bad = minors = 0
    for n in range(1, 5):
        for a in combinations_with_replacement(families, n):
            for d in range(1, 11):
                w = obstruction(a, d)
                if w:
                    # Two-point subalphabets. Evaluate actual Gaussian mixtures at the proposed counterexample.
                    x = (sum(w)-d)/2
                    s = np.array(list(map(sum, product(*[(0, v) for v in w]))))-sum(w)/2
                    logf = lambda u: logsumexp(-50*(u-s)**2)
                    assert logf(x-d/2) < logf(x+d/2)-1.
                    bad += 1
                else:
                    good += 1
                    minors += coefficients(a, d)
    print("Finite alphabet checks, ordered, failing, minors", good, bad, minors)


def density(y, a, b, v, q, sign):
    offsets = np.array([-b, 0., b])
    prob = np.array([.5*q*(1-sign), 1-q, .5*q*(1+sign)])
    def logf(u):
        return logsumexp(-.5*(u[:, None]-offsets)**2/v, axis=1, b=prob)
    return logf(y-a)-logf(y+a)


def monotonicity():
    rng = np.random.default_rng(51235)
    folded = 0
    for j in range(384):
        a = 1.
        b = [1., 2., .5][j] if j < 3 else rng.uniform(.25, 2.)
        q = [0., 1., 1., .5][j%4] if j < 12 else rng.random()
        sign = [-1., 0., 1.][j%3] if j < 9 else rng.uniform(-1., 1.)
        v = np.exp(rng.uniform(-3., 1.))
        center = -v*np.arctanh(sign)/b if abs(sign) < 1. else 0.
        y = center+np.linspace(-6., 6., 3001)
        raw = density(y, a, b, v, q, sign)
        fitted, possible, _ = project(raw, y, a, b, v, q, sign)
        assert np.diff(fitted).min() > -1.e-10
        if possible:
            folded += 1
            assert np.min(np.diff(raw)) < 0
        else:
            assert np.min(np.diff(raw)) > -1.e-10
        # Independent optimal monotone L-infinity radius on an ordered grid.
        best = np.max(np.maximum.accumulate(raw)-raw)/2
        np.testing.assert_allclose(np.max(abs(fitted-raw)), best, atol=2.e-10)
    print("Verified 384 single-rival channels, folded", folded)


def pair_noise():
    """Sharp uniform test for two ternary rivals no stronger than the target."""
    from scipy.optimize import brentq
    levels = np.sqrt(np.unique(power.powers("unaware"))/256)
    rng = np.random.default_rng(513509)
    for i, a in enumerate(levels):
        pairs = list(combinations_with_replacement(levels[:i+1], 2))

        def margin(db):
            v = 1/(200*10**(db/10))
            vals = []
            for b, c in pairs:
                for x, y in product([b/2, b], [c/2, c]):
                    z = np.array([a-x-y, a+x-y, a-x+y, a+x+y])
                    mass = np.exp(-z*z/(2*v))
                    vals.append((mass@z/mass.sum(), x, y))
            return min(vals)

        if i == 0:
            continue
        stop = brentq(lambda db: margin(db)[0], 0., 14.)
        # Direct density ratios on either side of the predicted boundary. Also use arbitrary priors.
        _, x, y = margin(stop)
        atoms = np.array([x+y, x-y, -x+y, -x-y])
        def direct(u, prior, offsets, db):
            v = 1/(200*10**(db/10))
            def logmass(z):
                return logsumexp(-.5*(z[:, None]-offsets)**2/v, b=prior, axis=1)
            return logmass(u-a)-logmass(u+a)
        right = direct(np.array([1.e-5]), .25, atoms, stop+.001)[0]
        assert right < -1.e-9
        minimum = np.inf
        for b, c in pairs:
            q = rng.dirichlet([.3]*3, size=(2, 4096))
            prior = (q[0, :, :, None]*q[1, :, None, :]).reshape(-1, 9)
            offsets = np.add.outer([-b, 0., b], [-c, 0., c]).ravel()
            u = rng.uniform(-5*a, 5*a, len(prior))
            delta = direct(u+1.e-5, prior, offsets, stop-.001)-direct(u-1.e-5, prior, offsets, stop-.001)
            minimum = min(minimum, delta.min())
        assert minimum > 0.
        print("Target, dB boundary, two half gaps, witness above, checks below, minimum", i, stop, x, y,
              right, len(pairs)*4096, minimum)


def operating(profile):
    from scipy.optimize import brentq
    ratios, sizes = np.unique(power.powers(profile), return_counts=True)
    assert len(ratios) == 3
    print(profile, ratios, sizes)
    for i, j in combinations(range(3), 2):
        a, b = np.sqrt(ratios[[i, j]]/256)
        critical = a*b/np.arctanh(a/b)
        print(i, j, "one fair, always-present rival, critical dB", 10*np.log10(1/(200*critical)))
        for db in [2.20, 3.00, 3.50]:
            v = 1/(200*10**(db/10))
            h = a*b/v
            margin = np.exp(-.5*b*b/v)*(b*np.sinh(h)-a*np.cosh(h))/a
            if margin <= 0:
                continue
            stop = brentq(lambda t: density(np.array([t]), a, b, v, 1., 0.)[0], a*1e-6, a+b+np.sqrt(v))
            def cdf(x):
                return ndtr((x-a+np.array([b, -b]))/np.sqrt(v)).mean()
            print(db, "q min", 1/(1+margin), "zero", stop, "sign error", cdf(0),
                  "Bayes error", cdf(-stop)+cdf(stop)-cdf(0))


if __name__ == "__main__":
    brute()
    finite()
    monotonicity()
    pair_noise()
    for table in ("unaware", "original"):
        operating(table)
