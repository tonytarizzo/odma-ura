"""Compress held-out symmetric chip interference to one three-point variable and a Gaussian."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

JOBS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JOBS/"046_unknown_load"), str(JOBS/"047_overlap")]
import radio
import search


def compress(variance, fourth, sixth):
    """Match variance and fourth cumulant. Match sixth when feasible, else minimize its absolute error."""
    v, k, l = np.broadcast_arrays(variance, fourth, sixth)
    # Work in chip units (rival amplitudes around one). Allow only accumulation roundoff.
    tol = 1e-11
    if np.any(v < -tol) or np.any(k+2*v*v < -tol*(1+v*v)):
        raise ArithmeticError("Inconsistent second and fourth moments")
    v = np.maximum(0., v)
    k = np.maximum(k, -2*v*v)
    if np.any(k*k-v*(l+v*(9*k+6*v*v)) > tol*(1+v**4)):
        raise ArithmeticError("Inconsistent sixth moment")
    lo = np.sqrt(np.maximum(0., -.5*k))
    hi = v
    # κ4 near zero with positive κ6 may require a very rare, large atom.
    hi = np.minimum(hi, np.divide(k*k, l, out=np.array(hi), where=(k>0) & (l>0)))
    boundary = (k <= 0) & (l >= 16*lo**3)
    hi = np.where(boundary, lo, hi)
    for _ in range(32):
        u = .5*(lo+hi)
        left = k*k > u*(l+u*(9*k+6*u*u))
        lo, hi = np.where(left, u, lo), np.where(left, hi, u)
    u = .5*(lo+hi)
    b2 = np.maximum(u, 3*u + np.divide(k, u, out=np.zeros_like(u), where=u>0))
    prob = np.divide(u, b2, out=np.zeros_like(u), where=b2>0)
    return prob, np.sqrt(b2), v-u


def likelihood(y, a, v, p, b):
    """Return log f(y-a)/f(y+a) and log f(y-a)/f(y) for the same scalar noise law."""
    with np.errstate(divide="ignore"):
        inactive = np.log1p(-p)
        active = np.log(p/2)-b*b/(2*v)

    def correction(r):
        z = r*b/v
        return np.logaddexp(inactive, np.logaddexp(active+z, active-z))

    pos = correction(y-a)
    return 2*a*y/v+pos-correction(y+a), (a*y-.5*a*a)/v+pos-correction(y)


def cumulants(pi, power):
    return power**2*pi*(1-3*pi), power**3*pi*(1-15*pi+30*pi*pi)


class Banks(search.Banks):
    """Use exactly Job 047 placement scores and cancellation schedule. Fixed signs stay Gaussian."""

    def __init__(self, s, y, h, refine=False):
        super().__init__(s, y, h, refine)
        self.width = self.model.code.n
        self.k4, self.k6 = np.zeros((2, self.model.n))
        for start in range(0, self.model.p, 1024):
            pats = np.arange(start, min(start+1024, self.model.p))
            at = self.model.positions[pats, 1:]
            q = self.pi[pats[:, None], at % 8]
            k, l = cumulants(q, self.model.pattern_energy[pats, None])
            self.k4 += np.bincount(at.ravel(), k.ravel(), minlength=self.model.n)
            self.k6 += np.bincount(at.ravel(), l.ravel(), minlength=self.model.n)

    def terms(self, p):
        q = self.pi[p, self.model.positions[p] % 8]
        q[0] = 0.
        return cumulants(q, self.model.pattern_energy[p])

    def identify(self, p):
        super().identify(p)
        k, l = self.terms(p)
        self.k4[self.model.positions[p]] -= k
        self.k6[self.model.positions[p]] -= l

    def llr(self, p, discrete):
        if not discrete:
            return super().llr(p, False)
        at, bias, w = self.contribution(p)
        y = self.y[at]-self.mean[at]
        y[0] += bias
        k, l = self.terms(p)
        v = (self.var[at]-w-self.noise)*self.width
        prob, amp, rem = compress(v, self.k4[at]-k, self.k6[at]-l)
        llr, guard = likelihood(y, self.model.amplitudes[p], self.noise+rem/self.width, prob, amp/np.sqrt(self.width))
        if not np.isfinite(llr).all() or not np.isfinite(guard).all():
            raise ArithmeticError("Nonfinite compressed likelihood")
        self.positive = guard.sum()
        return llr


def run(scenario, *, slack=6):
    """Job 045 constant-amplitude masks only. One receiver per process, as in Job 047."""
    if scenario.slots != 0:
        raise ValueError("Expected original Job 045 transmitter")
    with patch.object(search, "Banks", Banks):
        return search.run(scenario, method="guard", slack=slack)


def check_scalar():
    from scipy.special import logsumexp
    # Single signed atom, exact Gaussian, zero fourth moment, mixed, and infeasible sixth.
    q = np.array([[0, 0], [1, 0], [1/3, 0], [.16, .72], [1, .01], [.06, .1]])
    w = np.array([1., 1.4])
    v = (q*w).sum(1)
    k, l = (a.sum(1) for a in cumulants(q, w))
    p, b, r = compress(v, k, l)
    max_six = np.where(k > 0, np.inf, 16*np.maximum(0, -k/2)**1.5)
    assert l[4] > max_six[4] and np.all((p >= 0) & (p <= 1) & (r >= -1e-14))
    np.testing.assert_allclose(p*b*b+r, v, atol=1e-14)
    np.testing.assert_allclose(cumulants(p, b*b), [k, np.minimum(l, max_six)], atol=2e-8)
    x = np.array([-800., 0., 2., -5., .33, 400.])
    a, sigma2 = .7, r+.12

    def logf(y):
        return logsumexp(-.5*(y-np.array([-b, b, np.zeros_like(b)]))**2/sigma2,
                         b=np.array([p/2, p/2, 1-p]), axis=0)

    np.testing.assert_allclose(likelihood(x, a, sigma2, p, b), [logf(x-a)-logf(x+a), logf(x-a)-logf(x)], atol=1e-9)
    print("Ternary checks passed. Infeasible sixth, boundary:", l[4], max_six[4])


def check_regret():
    """Independent scalar quadrature: binary target, three interfering signs, variable noise."""
    from math import factorial
    from scipy.special import expit, roots_hermitenorm
    z, w = roots_hermitenorm(48)
    prior = np.array([1., 3., 3., 1.])/8
    shifts = np.array([-3., -1., 1., 3.])
    # KL between binary posteriors as an integrated variance, avoiding subtraction near equality.
    s, weights = np.polynomial.legendre.leggauss(8)
    s = (1+s)/2
    p, b, r = compress(3., -6., 48.)
    eighth = p*(1-63*p+420*p*p-630*p**3)*b**8
    laws = [(0., 0., 3., 4, -6.), (1., 3**.25, 3-np.sqrt(3), 6, 48-16*3**1.5), (p, b, r, 8, -816-eighth)]
    for sd in (8., 16., 32.):
        y = 1+shifts[:, None]+sd*z  # The negative target has identical average regret by symmetry.
        def f(u):
            return np.log(np.exp(-.5*((u[:, :, None]-shifts)/sd)**2) @ prior)
        true = f(y-1)-f(y+1)
        ratios = []
        for prob, amp, rest, m, delta in laws:
            model = likelihood(y, 1., sd*sd+rest, prob, amp)[0]
            diff = true-model
            field = model[:, :, None]+diff[:, :, None]*s
            kl = diff**2*((expit(field)*expit(-field)) @ (weights*s/2))
            regret = prior @ kl @ w / w.sum()
            ratios.append(regret*2*factorial(m-1)*sd**(2*m+2)/delta**2)
        print("Noise sd", sd, "regret / leading term for Gaussian, scaled, ternary:", np.round(ratios, 5))
    np.testing.assert_allclose(ratios, 1., atol=.04)


def norms(B, count):
    """Rows are candidate rival masks with entries equal to chip powers, zero off support."""
    m = B.sum(0).A1/count
    cross = (B.T @ B).toarray()/count
    both = cross-np.outer(m, m)
    np.fill_diagonal(both, 0.)
    mixed = 3*np.sum(both**2)
    fourth = mixed+np.sum((np.diag(cross)-3*m**2)**2)
    cube = (B.power(2).T @ B).toarray()/count
    k6 = np.diag(cube)-15*np.diag(cross)*m+30*m**3
    k42 = cube-np.outer(np.diag(cross), m)-6*cross*m[:, None]+6*np.outer(m*m, m)
    np.fill_diagonal(k42, 0.)
    k222 = 0.
    columns = B.tocsc()
    for i in range(len(m)-2):
        a, b = columns.indptr[i:i+2]
        group = B[columns.indices[a:b], i+1:]
        triple = (group.T @ group.multiply(columns.data[a:b, None])).toarray()/count
        u, v = m[i+1:], cross[i, i+1:]
        triple -= m[i]*cross[i+1:, i+1:]+np.outer(u, v)+np.outer(v, u)-2*m[i]*np.outer(u, u)
        k222 += np.sum(np.triu(triple, 1)**2)
    return fourth, mixed, np.sum(k6**2)+15*np.sum(k42**2)+90*k222


def physical():
    """Exact prior coefficients on three suffix projections. No transmitted labels or trial records."""
    from math import comb
    from scipy.sparse import csr_matrix
    model = radio.geometry(4601000, 0)
    last = model.positions[:, 0].max()
    # Sign independence through six for variable positions is certified separately by structure.py.
    P, h = model.p, 249
    A = csr_matrix((np.repeat(model.pattern_energy, 255), model.positions[:, 1:].ravel(), np.arange(P+1)*255),
                   shape=(P, model.n))
    # Positive quadrature on the number of same-prefix rivals: integrate all cubics exactly.
    indices = np.arange(4)
    basis = np.array([[comb(j, r) for j in range(4)] for r in range(4)])
    prior = np.array([comb(h, r)/P**r for r in range(4)])
    weight = np.linalg.solve(basis, prior)
    assert (weight > 0).all() and np.allclose(basis @ weight, prior)
    scale = weight @ ((h-indices)**1.5-(h-indices))/(h**1.5-h)
    print("Multiply physical amplitudes by 16. Last fixed sign at", last)
    print("mask sites fourth² mixed/fourth² sixth² excluded-sixth² stratified/unstratified regret coefficient")
    for p in [0, 5462, 10923]:
        at = model.positions[p, model.positions[p] > last]
        B = A[:, at]
        fourth, mixed, sixth = norms(B, P)
        B.data[B.indptr[p]:B.indptr[p+1]] = 0.
        B.eliminate_zeros()
        excluded = norms(B, P-1)[2]
        print(p, len(at), fourth, mixed/fourth, sixth, excluded, scale**2*excluded/sixth)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    check_scalar()
    check_regret()
    physical()
