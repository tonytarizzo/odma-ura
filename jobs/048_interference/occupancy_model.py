"""Residual-power calibration and leave-one-chip placement scores for Job 047's guarded search."""
from importlib import import_module
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "046_unknown_load"))
import radio

search = import_module("jobs.047_overlap.search")


def offset(scores, energy, target):
    """A common intercept gives uniform occupancy for flat evidence and preserves relative odds."""
    if target == 0:
        return -np.inf
    base = logit(target/energy.sum())
    return brentq(lambda b: (energy*expit(scores+b)).sum()-target, base-scores.max()-1, base-scores.min()+1)


class Occupancy(search.Banks):
    def __init__(self, s, y, h, refine=False):
        m = s.model
        self.model, self.y, self.noise = m, y, s.noise_var
        # The same energy inverse as Job 046, now applied to the current residual.
        # Interpret it as packet energy under the nominal IID coherent-mean correction.
        raw, _ = radio.estimate(radio.Observation(m, y, self.noise, 0))
        power = min(raw, radio.MAX_K*m.pattern_energy.max())
        self.rank = np.empty(m.p)
        self.pi = np.empty_like(m.amplitudes)
        self.flat = np.all(m.amplitudes == m.amplitudes[:, :1])
        edges = np.r_[0, np.flatnonzero(np.diff(m.pattern_energy))+1, m.p]
        groups = [slice(b, e) for b, e in zip(edges[:-1], edges[1:])]
        for block in groups:
            i = block.start
            left = max(0., power-m.pattern_energy[i])
            v = self.noise + left/m.n
            at = m.positions[block]
            if self.flat:
                a = m.amplitudes[i, 0]
                field = a*(y-left*m.mean)/v
                terms = (np.logaddexp(field, -field)-math.log(2.)-a*a/(2*v))[at]
                terms[:, 0] = field[at[:, 0]]-a*a/(2*v)
            else:
                # A shaped word or a removed count chip needs its own amplitude on every edge.
                a = m.amplitudes[block]
                field = a*(y-left*m.mean)[at]/v
                terms = np.logaddexp(field, -field)-math.log(2.)
                terms[:, 0] = field[:, 0]
                terms -= a*a/(2*v)
            self.scores(block, terms)
        self.fit(power, groups)
        if refine:
            for start in range(0, m.p, 256):
                block = slice(start, start+256)
                u, v = self.without(block)
                a = m.amplitudes[block]
                field = a*u/v
                terms = np.logaddexp(field, -field)-math.log(2.)
                terms[:, 0] = field[:, 0]
                self.scores(block, terms-a*a/(2*v))
            self.fit(power, groups)

        self.cleared = np.zeros(m.p, bool)
        # A flat chip index identifies the exact omitted coordinate for each rival.
        top = np.argsort(-self.pi.max(1), kind="stable")[:4*h]
        index = (top[:, None]*m.code.n+np.arange(1, m.code.n)).ravel()
        sites = m.positions.ravel()[index]
        weight = self.pi.ravel()[index]*m.amplitudes.ravel()[index]**2
        self.rivals = []
        for _ in range(2):
            best = np.full(m.n, -1.)
            np.maximum.at(best, sites, weight)
            chosen = (weight >= 0) & (weight == best[sites])
            ids = np.full(m.n, -1, int)
            ids[sites[chosen]] = index[chosen]
            self.rivals.append(ids)
            weight[index == ids[sites]] = -1.

    def scores(self, block, terms):
        self.rank[block] = terms.sum(1)
        self.pi[block] = self.rank[block, None]-terms

    def fit(self, power, groups):
        m = self.model
        self.pi += offset(self.rank, m.pattern_energy, power)
        expit(self.pi, out=self.pi)
        self.mean = np.zeros(m.n)
        self.var = np.full(m.n, self.noise)
        for block in groups:
            at, a = m.positions[block], m.amplitudes[block.start, 0]
            q = self.pi[block]
            if self.flat:
                self.var += a*a*np.bincount(at.ravel(), q.ravel(), minlength=m.n)
            else:
                self.var += np.bincount(at.ravel(), (m.amplitudes[block]**2*q).ravel(), minlength=m.n)
                a = m.amplitudes[block, 0]
            np.add.at(self.mean, at[:, 0], a*q[:, 0])
            np.add.at(self.var, at[:, 0], -(a*q[:, 0])**2)

    def contribution(self, p):
        at, a, q = self.model.positions[p], self.model.amplitudes[p], self.pi[p]
        mean = a[..., 0]*q[..., 0]
        var = a*a*q
        var[..., 0] -= mean**2
        return at, mean, var

    def without(self, p):
        at, mean, var = self.contribution(p)
        u = self.y[at]-self.mean[at]
        u[..., 0] += mean
        return u, self.var[at]-var

    def llr(self, p, discrete):
        assert discrete
        m = self.model
        u, v = self.without(p)
        i, j = (ids[m.positions[p]] for ids in self.rivals)
        q = i//m.code.n
        index = np.where((q == p) | self.cleared[q], j, i)
        q = index//m.code.n
        keep = (index >= 0) & (q != p) & ~self.cleared[q]
        prob = np.where(keep, self.pi.ravel()[index], 0.)
        rival, a = m.amplitudes.ravel()[index], m.amplitudes[p]
        v -= prob*rival*rival
        if not np.isfinite(v).all() or np.any(v < self.noise-1e-12):
            raise ArithmeticError("Invalid residual variance")

        def mixture(z):
            return np.log(1-prob+prob*np.exp(-rival*rival/(2*v))*np.cosh(z*rival/v))

        positive = mixture(u-a)
        self.positive = ((a*u-.5*a*a)/v+positive-mixture(u)).sum()
        return 2*a*u/v+positive-mixture(u+a)


def run(scenario, *, slack=6):
    if scenario.slots:
        raise ValueError("Expected the Job 045 pilot-free transmitter")
    with patch.object(search, "Banks", Occupancy):
        return search.run(scenario, method="guard", slack=slack)


def check():
    """Independent direct chip likelihoods on a tiny bank, including cleared rivals."""
    from types import SimpleNamespace
    rng = np.random.default_rng(48011)
    n, size, noise = 17, 4, .2
    energy = np.repeat(radio.LEVELS, 3)
    pos = np.stack([rng.choice(n, size, replace=False) for _ in energy])
    amp = np.sqrt(energy[:, None]/size)*np.ones_like(pos)
    mean = np.bincount(pos[:, 0], amp[:, 0], minlength=n)/len(pos)
    model = SimpleNamespace(p=len(pos), n=n, positions=pos, amplitudes=amp, pattern_energy=energy, mean=mean,
                            code=SimpleNamespace(n=size))
    y = rng.normal(size=n)
    y *= np.sqrt((4+n*noise)/(y @ y))
    with patch.object(radio, "N", n):
        s = SimpleNamespace(model=model, noise_var=noise)
        power, _ = radio.estimate(radio.Observation(model, y, noise, 0))
        for refine in (False, True):
            bank = Occupancy(s, y, 4, refine)
            b = offset(bank.rank, energy, power)
            np.testing.assert_allclose(expit(bank.rank+b) @ energy, power)
            if not refine:
                for p in range(model.p):
                    at, a = pos[p], amp[p]
                    v = noise + (power-energy[p])/n
                    f = a*(y[at]-(power-energy[p])*mean[at])/v
                    terms = np.log(np.cosh(f))
                    terms[0] = f[0]
                    terms -= a*a/(2*v)
                    np.testing.assert_allclose(bank.pi[p], expit(terms.sum()-terms+b))
            for p in range(model.p):
                llr, score = bank.llr(p, True), 0.
                for chip, site in enumerate(pos[p]):
                    u, v = y[site], noise
                    candidates = {}
                    for q, j in zip(*np.nonzero(pos == site)):
                        if q <= p:
                            continue
                        prob, a = bank.pi[q, j], amp[q, j]
                        if j == 0:
                            u -= prob*a
                            v += prob*(1-prob)*a*a
                        else:
                            v += prob*a*a
                            candidates[q*size+j] = prob, a
                    z = next((r[site] for r in bank.rivals if r[site] in candidates), None)
                    prob, a = candidates.get(z, (0., 0.))
                    v -= prob*a*a

                    def logpdf(x):
                        law = [(0., 1-prob), (-a, prob/2), (a, prob/2)]
                        return np.log(sum(w*np.exp(-.5*(u-x-t)**2/v) for t, w in law))

                    signal = amp[p, chip]
                    np.testing.assert_allclose(llr[chip], logpdf(signal)-logpdf(-signal), atol=1e-13)
                    score += logpdf(signal)-logpdf(0.)
                np.testing.assert_allclose(bank.positive, score, atol=1e-13)
                bank.identify(p)
    print("Residual calibration, chip exclusions, mixture and guarded scores passed.")


if __name__ == "__main__":
    check()
