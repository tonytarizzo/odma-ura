"""Two explicit signed competitors on each chip. The remaining contributions use Job 047 moments."""
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

import search


class Double(search.Banks):
    def __init__(self, s, y, h, refine=False):
        super().__init__(s, y, h, refine)
        # A third stored mask allows the tagged mask to be dropped without losing either leading competitor.
        top = np.argsort(-self.pi.max(1), kind="stable")[:4*h]
        sites = self.model.positions[top, 1:].ravel()
        masks = np.repeat(top, self.model.code.n-1)
        ok = (masks != self.rivals[0][sites]) & (masks != self.rivals[1][sites])
        sites, masks = sites[ok], masks[ok]
        power = self.pi[masks, sites%8]*self.model.pattern_energy[masks]
        best = np.full(self.model.n, -1.)
        np.maximum.at(best, sites, power)
        selected = power == best[sites]
        third = np.full(self.model.n, -1, int)
        third[sites[selected]] = masks[selected]
        self.rivals.append(third)

    def llr(self, p, discrete):
        if not discrete:
            raise ValueError("Expected the discrete demapper")
        at, b, w = self.contribution(p)
        a = self.model.amplitudes[p]
        y = self.y[at]-self.mean[at]
        y[0] += b
        v = self.var[at]-w
        first, second, third = (r[at] for r in self.rivals)

        def active(r):
            return (r >= 0) & (r != p) & ~self.cleared[r]

        left = np.where(active(first), first, second)
        right = np.where(active(first) & active(second), second, third)
        offsets, weights = [], []
        for r in (left, right):
            q = np.where(active(r), self.pi[r, at%8], 0.)
            amp = self.model.amplitudes[r, 0]
            v -= q*amp**2
            offsets.append(np.stack((-amp, np.zeros_like(amp), amp)))
            weights.append(np.stack((.5*q, 1-q, .5*q)))
        if not np.all(v >= self.noise-1e-12):
            raise ArithmeticError("Invalid residual variance")
        z = (offsets[0][:, None]+offsets[1]).reshape(9, -1)
        weight = (weights[0][:, None]*weights[1]).reshape(9, -1)
        u = np.stack((y-a, y+a, y))
        pos, neg, blank = logsumexp(-.5*(u[:, None]-z)**2/v, b=weight, axis=1)
        self.positive = (pos-blank).sum()
        return pos-neg


def run(scenario, *, method, slack=6):
    if method != "double":
        raise ValueError(f"Unexpected method {method}")
    with patch.object(search, "Banks", Double):
        return search.run(scenario, method="guard", slack=slack)
