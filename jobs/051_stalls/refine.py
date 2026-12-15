"""All-placement refinement with a one-sided uniform error bound and exact shortlist in real arithmetic."""
import ctypes
from functools import lru_cache

import numpy as np

import convolution
from receiver import feedback


@lru_cache(maxsize=1)
def kernel():
    convolution.kernel()
    f = ctypes.CDLL(str(convolution.BINARY)).refine
    index = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, ctypes.c_int, index, real, real, real, ctypes.c_double, ctypes.c_double, real, real]
    f.restype = ctypes.c_int
    return f


def bound(radius):
    return 255*(4.5/np.exp(3))*radius**3


def scores(bank, groups, h, radius, *, projected=False):
    m = bank.model
    if not bank.flat or m.code.n != 256 or not 0 <= radius <= .2 or ctypes.sizeof(ctypes.c_long) != 8:
        raise ValueError("Expected flat length-256 packets with 64-bit positions")
    terms = np.empty_like(bank.pi)
    y = bank.y-bank.mean
    if not (terms.shape == bank.pi.shape == m.positions.shape == (m.p, 256) and bank.rank.shape == (m.p,)
            and y.shape == bank.var.shape == (m.n,)):
        raise ValueError("Inconsistent model dimensions")
    quick = 0
    if projected:
        if np.any(m.amplitudes[:,0]) or np.any(m.amplitudes[:,1:]!=m.amplitudes[:,1:2]):
            raise ValueError("Expected one isolated measurement and equal remaining chips")
        # The native routine also evaluates a fixed chip. Zero its cavity weight before discarding that term.
        bank.pi[:,0] = 0.
    for part in groups:
        cheap = kernel()(m.n, part.stop-part.start, m.positions[part], bank.pi[part], y, bank.var,
                         m.amplitudes[part.start, int(projected)], radius/(1+radius), terms[part], bank.rank[part])
        if cheap < 0:
            raise ArithmeticError("Invalid cavity")
        quick += cheap
    if projected:
        terms[:,0] = 0.
        bank.rank[:] = terms.sum(axis=1)
    size = h+5
    limit = np.partition(bank.rank, -size)[-size]-bound(radius)-1.e-9
    exact = np.flatnonzero(bank.rank >= limit)
    for start in range(0, len(exact), 512):
        block = exact[start:start+512]
        u, v = bank.without(block)
        a = m.amplitudes[block]
        field = a*u/v
        value = np.logaddexp(field, -field)-np.log(2.)
        value[:, 0] = field[:, 0]
        terms[block] = value-a*a/(2*v)
        bank.rank[block] = terms[block].sum(1)
    np.subtract(bank.rank[:, None], terms, out=bank.pi)
    return quick, len(exact)


class Refined:
    radius = .002

    def __init__(self, s, y, h, refine, *, method):
        self.refine_h = h if refine else 0
        if method != "joint":
            raise ValueError("Expected the standard signed shortlist")
        super().__init__(s, y, h, refine=False, method=method)

    def fit(self, power, groups):
        super().fit(power, groups)
        if self.refine_h:
            self.quick, self.exact = scores(self, groups, self.refine_h, self.radius)
            super().fit(power, groups)


class Bounded(Refined, feedback.Feedback):
    pass


class Compiled(Bounded):
    radius = 0.


class AllBounded(Refined, convolution.AllSigned):
    pass

class Stronger(AllBounded):
    """Keep only strictly stronger rivals discrete. Fold other signed moments into the background."""
    def update_messages(self, messages, method):
        super().update_messages(messages, method)
        a = self.levels[self.group, None]
        self.mu = a*self.prob*self.signed
        self.variance = a*a*self.prob-self.mu**2
        self.moments = np.zeros((2, len(self.levels), self.model.n))
        for g in np.unique(self.group):
            use = self.group == g
            for dest, values in zip(self.moments, [self.mu, self.variance]):
                dest[g] = np.bincount(self.site[use].ravel(), values[use].ravel(), minlength=self.model.n)
        self.moments = self.moments.cumsum(1)

    def identify(self, p):
        t = self.lookup[p]
        for sums, values in zip(self.moments, [self.mu, self.variance]):
            sums[self.group[t]:, self.site[t]] -= values[t]
        super().identify(p)

    def components(self, t, at):
        group = self.group[t]
        mean, variance = self.moments[:, group, at]
        u = self.y[at]-self.background[at]-mean+self.mu[t]
        v = self.rest[at]+variance-self.variance[t]
        if not np.all(v >= self.noise-1e-12):
            raise ArithmeticError("Invalid moment match")
        return self.removed | (self.group <= group), u, v
