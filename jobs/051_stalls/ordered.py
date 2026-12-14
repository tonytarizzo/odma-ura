"""A sharp monotonicity test for the single ternary rival in the signed demapper."""
import numpy as np

from refine import Bounded


def project(llr, y, a, b, v, q, sign):
    if np.any(b > 2*a):
        raise ValueError("The central criterion needs b <= 2a")
    valid = (q > 0.) & (np.abs(sign) < 1.)
    eta = np.arctanh(np.where(valid, sign, 0.))
    center = -v*eta/b
    mid = -2*a*eta/b
    # Multiply C+cosh(h) by q*sqrt(1-sign^2)*exp(-b^2/(2v)), including degenerate cases.
    s = q*np.sqrt(np.maximum(0., 1.-sign*sign))*np.exp(-b*b/(2*v))
    h = a*b/v
    possible = valid & (s*(b*np.sinh(h)-a*np.cosh(h)) > a*(1.-q))
    changed = possible & ((llr-mid)*(y-center) < 0.)
    return np.where(changed, mid, llr), possible, changed


class Ordered(Bounded):
    def llr(self, p, discrete):
        raw = super().llr(p, discrete)
        m = self.model
        at, a = m.positions[p], m.amplitudes[p]
        y, v = self.without(p)
        left, right = (r[at] for r in self.rivals)
        old = left//m.code.n
        replace = (p == old) | self.cleared[old]
        ix = np.where(replace, right, left)
        other = ix//m.code.n
        q = np.where((ix >= 0) & (p != other) & ~self.cleared[other], self.pi.ravel()[ix], 0.)
        b = m.amplitudes.ravel()[ix]
        sign = self.cavity[replace.astype(int), at]
        mu = q*sign*b
        y += self.delta[p]+mu
        v += self.delta[p]**2-q*b**2+mu**2
        soft, possible, changed = project(raw, y, a, b, v, q, sign)
        self.raw = raw
        self.order_counts = [1, int(changed[1:].any()), int(possible[1:].sum()), int(changed[1:].sum()),
                             int((raw[1:]*soft[1:] < 0.).sum())]
        return soft
