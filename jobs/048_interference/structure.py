"""Derivative sign feedback for the pilot-free B100 receiver. Run directly for algebra and cavity checks.

The maximum-entropy mode matches sign moments through order 14 (spectrum.py checks orders 9 to 15).
Every feasible law obeys the short checks almost surely. Their common solution space contains the
true linear code, so uniform V satisfies all remaining low-order moments and maximizes entropy.

For fixed independent output-symmetric chip channels, predicting one sign from all other observations
under squared loss with unrestricted [-1,1] actions, its posterior mean is minimax over these laws.
Multiplication by any v in V induces coordinatewise output involutions and multiplies prediction i
by v_i. Risk is constant on V, so Bayes risk under feasible uniform V is the worst-case risk too.
This guarantee concerns exact channel factors. Estimated interference, adaptive cancellation and
complete-message count loss are outside it.
"""
from collections import defaultdict
from functools import partial
from itertools import combinations
from math import comb
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

JOBS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JOBS/"047_overlap"), str(JOBS/"046_unknown_load")]
import radio
import search


class Derivative:
    """D_j=X_j X_{j+128} has the true rank-22 law by default. Both modes relax X_1,...,X_127 to iid given D."""
    def __init__(self, maximum=False):
        if maximum:
            # Rank 38: one independent offset per low-five-bit slice, 4 slopes for bit 5 and 2 for bit 6.
            shared = np.arange(1 << 6)
            masks = [(1 << (r%4), 16 << (r%2)) for r in range(32)]
            features = np.arange(4)
        else:
            # Rank 22: one independent offset per low-three-bit slice. The remaining terms
            # are linear in the high bits plus one quadratic (bit 3 times bit 4).
            shared = np.arange(1 << 14)
            masks = [(1+2*r, (1+2*r)<<4, (1+2*(r%4))<<8, (1+2*(r%2))<<11, 1<<13) for r in range(8)]
            high = np.arange(16)
            features = high + 16*((high & 3) == 3)
        parity = np.array([v.bit_count() % 2 for v in range(len(shared))])
        self.state = [sum(parity[shared & m] << j for j, m in enumerate(row)) for row in masks]
        forms = np.arange(1 << len(masks[0]))
        self.sign = 1. - 2.*parity[forms[:, None] & features]
        self.pos = (self.sign > 0).astype(float)
        self.neg = 1. - self.pos

    def message(self, llr, evidence=False):
        """Exact leave-one-chip means under this supercode and independent input likelihoods."""
        x, y = llr.reshape(2, 128)/2
        g = (np.logaddexp(x+y, -x-y) - np.logaddexp(x-y, -x+y))/2
        g[0] = y[0]  # X_0 = +1.
        field = g.reshape(-1, len(self.state)).T @ self.sign.T
        logs = np.logaddexp(field, -field)
        score = sum(row[state] for row, state in zip(logs, self.state))
        mass = np.exp(score-score.max())
        marginal = np.stack([np.bincount(s, weights=mass, minlength=len(self.sign)) for s in self.state])
        # Restore the two offset probabilities separately to avoid subtracting near-unit means.
        plus, minus = np.exp(field-logs)*marginal, np.exp(-field-logs)*marginal
        a = plus @ self.pos + minus @ self.neg
        b = plus @ self.neg + minus @ self.pos
        if np.all((a > 0) & (b > 0)):
            odds = .5*(np.log(a)-np.log(b))
        else:
            # At high SNR the less likely sign can have no representable linear mass.
            # Regroup the full state scores in log space before selecting the sign of the offset.
            grouped = np.full_like(logs, -np.inf)
            for row, state in zip(grouped, self.state):
                np.logaddexp.at(row, state, score)
            other = (grouped-logs)[:, :, None]
            signed = field[:, :, None]*self.sign
            odds = .5*(logsumexp(other+signed, axis=1)-logsumexp(other-signed, axis=1))
            if not np.isfinite(odds).all():
                raise ArithmeticError("Unresolved derivative likelihood ratio")
        extrinsic = np.tanh(odds.T.ravel()-g)
        signs = np.tanh(llr.reshape(2, 128)/2)
        signs[0, 0] = 1.
        result = (extrinsic*signs[::-1]).ravel()
        result[0] = 1.
        if evidence:
            # Ratio against independent signs, both models with X_0=+1. Deleting a variable chip kills its pair field.
            def logcosh(x):
                return np.logaddexp(x, -x)-np.log(2.)
            logz = logsumexp(score)-np.log(len(score))-len(self.state)*np.log(2.)-logcosh(g).sum()
            post = odds.T.ravel()
            omitted = np.tile(logz+logcosh(post-g)+logcosh(g)-logcosh(post), 2)
            omitted[0] = logz
            return result, omitted, logz
        return result


class Structured(search.Banks):
    def __init__(self, s, y, h, refine=False, *, maximum=False):
        super().__init__(s, y, h, refine)
        derivative = Derivative(maximum)
        queue = np.argsort(-self.rank, kind="stable")[:h+5]
        # One simultaneous update per round. The input likelihoods and placement weights are estimates.
        baseline = super().llr
        estimates = {p: derivative.message(baseline(p, True)) for p in queue}
        self.cavity = np.zeros((2, len(y)))
        self.delta = {}
        for p, m in estimates.items():
            at = self.model.positions[p]
            m[0] = 0.  # Fixed sign already accounted for in the baseline moments.
            for channel, rivals in zip(self.cavity, self.rivals):
                match = rivals[at] == p
                channel[at[match]] = m[match]
            shift = self.model.amplitudes[p]*self.pi[p, at%8]*m
            self.delta[p] = shift
            self.mean[at] += shift
            self.var[at] -= shift**2

    def identify(self, p):
        super().identify(p)
        at = self.model.positions[p]
        self.mean[at] -= self.delta[p]
        self.var[at] += self.delta[p]**2

    def llr(self, p, discrete):
        if not discrete:
            raise ValueError("Expected guarded discrete demapping")
        at, b, w = self.contribution(p)
        a = self.model.amplitudes[p]
        first, second = (r[at] for r in self.rivals)
        replace = (first == p) | self.cleared[first]
        r = np.where(replace, second, first)
        active = (r >= 0) & (r != p) & ~self.cleared[r]
        q = np.where(active, self.pi[r, at%8], 0.)
        amp = self.model.amplitudes[r, 0]
        m = self.cavity[replace.astype(int), at]
        # Remove the tag and explicit competitor from both nuisance moments.
        mu = q*amp*m
        y = self.y[at]-self.mean[at]+self.delta[p]+mu
        y[0] += b
        v = self.var[at]-w+self.delta[p]**2-q*amp**2+mu**2
        if not np.all(v >= self.noise-1e-12):
            raise ArithmeticError("Invalid residual variance")
        weight = np.stack((q*(1-m)/2, 1-q, q*(1+m)/2))
        offset = np.stack((-amp, np.zeros_like(amp), amp))
        u = np.stack((y-a, y+a, y))
        pos, neg, blank = logsumexp(-.5*(u[:, None]-offset)**2/v, b=weight, axis=1)
        self.positive = (pos-blank).sum()
        return pos-neg


def run(scenario, *, slack=6, maximum=False):
    with patch.object(search, "Banks", partial(Structured, maximum=maximum)):
        return search.run(scenario, method="guard", slack=slack)


def verify():
    from framework.polar_projected_code import BinaryBasis, fwht, integer
    code = radio.PolarCode(86, 256, 16, 128)
    g = code.encode(np.eye(86, dtype=np.uint8)).T
    assert not g[0].any() and g[1:].any(axis=1).all()
    d = g[:128] ^ g[128:]
    assert not d[:, 22:].any()
    der, maximum = Derivative(), Derivative(True)

    def design(model, bits):
        slices = len(model.state)
        offsets = (np.arange(128)[:, None] % slices == np.arange(slices)).astype(int)
        shared = model.sign[np.array(model.state)[:, 1 << np.arange(bits)]] < 0
        return np.c_[offsets, shared.transpose(2, 0, 1).reshape(128, bits)]

    exact, relaxed = design(der, 14), design(maximum, 6)
    for mat, rank in ((d, 22), (exact, 22), (np.c_[d, exact], 22), (relaxed, 38), (np.c_[d, relaxed], 38)):
        assert len(BinaryBasis(map(integer, mat.T)).rows) == rank

    # With the first 22 payload bits fixed, no nonempty XOR of <=8 distinct remaining
    # variable columns vanishes. Enumerate subsets of size <=4 ordered by largest element.
    cols = np.packbits(g[1:128, 22:], axis=1).copy().view(np.uint64).ravel()
    keys = np.empty(sum(comb(127, k) for k in range(5)), dtype=np.uint64)
    keys[0] = 0
    prev, end = 0, 1
    for k in range(1, 5):
        start = end
        for j, col in enumerate(cols):
            n = comb(j, k-1)
            keys[end:end+n] = col ^ keys[prev:prev+n]
            end += n
        prev = start
    keys.sort()
    assert end == len(keys) and not np.any(keys[1:] == keys[:-1])
    print("Distinct XORs", end, "bytes", keys.nbytes)
    del keys

    # All checks through order eight on variable chips are therefore derivative checks.
    masks = d[:, :22] @ (1 << np.arange(22))
    pairs = defaultdict(list)
    for i, j in combinations(range(128), 2):
        pairs[masks[i] ^ masks[j]].append((i, j))
    assert len(set(masks)) == 128 and 0 not in masks and set(masks).isdisjoint(pairs)
    checks = {tuple(sorted(a+b)) for group in pairs.values() for a, b in combinations(group, 2)}
    assert len(checks) == 1888 and np.all(np.bincount(np.array(list(checks)).ravel()) == 59)
    assert len(BinaryBasis(sum(1 << i for i in h) for h in checks).rows) == 90
    assert not np.any(relaxed[np.array(list(checks))].sum(axis=1) % 2)
    print("Derivative ranks 22, 38 and short-check rank 90 verified")
    short = [check for check in checks if 0 in check]
    # Removing the queried sign from each check gives the numerator's leading multilinear terms.
    k = np.bincount(np.array(short).ravel(), minlength=128)
    assert len(short) == 59 and np.count_nonzero(k[1:]) == 63
    print("Variable-chip checks of weights 7, 8", len(short), len(checks)-len(short))
    print("Degree-6 and degree-7 leading chips", 2*np.count_nonzero(k[1:])+1, 2*np.count_nonzero(k == 0))

    # Independent 2^22-state marginalization. This is a verifier only.
    llr = np.random.default_rng(48082).normal(size=256)
    t = np.tanh(llr.reshape(2, 128)/2)
    t[0, 0] = 1.
    z = t.prod(axis=0)
    scores = fwht(np.bincount(masks, weights=np.arctanh(z), minlength=1 << 22))
    post = fwht(np.exp(scores-scores.max()))
    mean = post[masks]/post[0]
    # Independent rank-38 posterior by conditioning on the six shared coefficients.
    j = np.arange(128)
    joint = np.zeros(128)
    mass = 0.
    for w in range(64):
        b, c = (w >> (j%4)) & 1, (w >> (4+j%2)) & 1
        sign = 1.-2.*((b*(j//32)+c*(j//64)) % 2)
        field = np.bincount(j%32, weights=sign*np.arctanh(z))
        prob = np.cosh(field).prod()
        mass += prob
        joint += prob*sign*np.tanh(field[j%32])
    for model, m in ((der, mean), (maximum, joint/mass)):
        expected = (t[::-1]*((m-z)/(1-m*z))).ravel()
        expected[0] = 1.
        np.testing.assert_allclose(model.message(llr), expected, atol=3e-13, rtol=0.)
        for field in (50., 60.):
            strong = np.full(256, field)
            np.testing.assert_allclose(model.message(strong), 1., atol=1e-13, rtol=0.)
            strong[129] = 0.
            np.testing.assert_allclose(model.message(strong)[129], 1., atol=1e-13, rtol=0.)
        start = perf_counter()
        for _ in range(100):
            model.message(llr)
        print("Shared states", len(model.state[0]), "map bytes", sum(s.nbytes for s in model.state),
              "ms per cavity", 10*(perf_counter()-start))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    verify()
