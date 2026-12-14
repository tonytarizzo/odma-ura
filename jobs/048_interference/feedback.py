"""Simultaneous extrinsic updates of placement odds and sign means before serial cancellation."""
from functools import partial
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit, logsumexp

from occupancy_model import Occupancy, search
from structure import Derivative


class Feedback(Occupancy):
    def __init__(self, s, y, h, refine=False, *, method):
        super().__init__(s, y, h, refine)
        der = Derivative(maximum=method == "joint38")
        self.test = method == "joint_test"
        self.der, self.left = der, h
        rank = method == "joint_rank"
        queue = np.argsort(-self.rank, kind="stable")[:(h+5)*(2 if rank else 1)]
        if rank:
            self.rank.fill(-np.inf)
        messages = {}
        for p in queue:
            llr = super().llr(p, True)
            messages[p] = der.message(llr, evidence=True)
            if rank:
                self.rank[p] = self.positive + log_average(llr) + messages[p][2]
        if method == "joint2":
            original = self.pi[queue], self.mean.copy(), self.var.copy()
            self.update_messages(messages, method)
            messages = {p: der.message(self.llr(p, True), evidence=True) for p in queue}
            self.pi[queue], self.mean, self.var = original
        self.update_messages(messages, method)

    def update_messages(self, messages, method):
        self.delta = {}
        self.cavity = np.zeros((2, self.model.n))
        for p, (sign, correction, _) in messages.items():
            at, a = self.model.positions[p], self.model.amplitudes[p]
            if method != "joint_sign":
                q = self.pi[p]
                new = expit(logit(q)+correction)
                self.mean[at[0]] += a[0]*(new[0]-q[0])
                self.var[at] += a*a*(new-q)
                self.var[at[0]] -= a[0]**2*(new[0]**2-q[0]**2)
                self.pi[p] = new
            sign[0] = 0.
            for channel, rival in zip(self.cavity, self.rivals):
                used = rival[at]//len(at) == p
                channel[at[used]] = sign[used]
            shift = a*self.pi[p]*sign
            self.mean[at] += shift
            self.var[at] -= shift**2
            self.delta[p] = shift

    def identify(self, p):
        self.left -= 1
        super().identify(p)
        at = self.model.positions[p]
        self.mean[at] -= self.delta[p]
        self.var[at] += self.delta[p]**2

    def llr(self, p, discrete):
        if not discrete:
            raise ValueError("Expected discrete channel")
        m = self.model
        at, a = m.positions[p], m.amplitudes[p]
        y, v = self.without(p)
        left, right = (r[at] for r in self.rivals)
        q = left//m.code.n
        replace = (p == q) | self.cleared[q]
        ix = np.where(replace, right, left)
        q = ix//m.code.n
        prob = np.where((ix >= 0) & (p != q) & ~self.cleared[q], self.pi.ravel()[ix], 0.)
        amp = m.amplitudes.ravel()[ix]
        sign = self.cavity[replace.astype(int), at]
        mu = prob*sign*amp
        y += self.delta[p]+mu
        v += self.delta[p]**2-prob*amp**2+mu**2
        if not np.all(v >= self.noise-1e-12):
            raise ArithmeticError("Invalid residual variance")
        weights = np.stack((prob*(1-sign)/2, 1-prob, prob*(1+sign)/2))
        offsets = np.stack((-amp, np.zeros_like(amp), amp))
        u = np.stack((y-a, y+a, y))
        pos, neg, blank = logsumexp(-.5*(u[:, None]-offsets)**2/v, b=weights, axis=1)
        self.positive = (pos-blank).sum()
        llr = pos-neg
        if self.test:
            # The old guard charges the full message prior. Include the active-mask alternative in its denominator.
            logz = self.der.message(llr, evidence=True)[2]
            active = self.positive + log_average(llr) + logz
            self.positive -= np.logaddexp(0., np.log(self.left/m.p)+active)
        return llr


def log_average(llr):
    return np.sum(np.logaddexp(0., -llr[1:])-np.log(2.))


def run(scenario, *, method="joint", slack=6):
    if method == "joint12":
        method, slack = "joint", 12
    if method not in ("joint", "joint_sign", "joint38", "joint_rank", "joint_test", "joint2"):
        raise ValueError("Unknown feedback variant")
    with patch.object(search, "Banks", partial(Feedback, method=method)):
        return search.run(scenario, method="guard", slack=slack)
