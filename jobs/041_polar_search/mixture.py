"""A moment-preserving ternary channel for the strongest potential chip collider."""
import numpy as np
from scipy.special import logsumexp

from fold_attribution import moments


def candidates(est):
    """Stable top two eligible (placement, chip) incidences per physical coordinate."""
    p, n = est.pos.shape
    eligible = np.flatnonzero(~est.constant)
    pos = est.pos[:, eligible].ravel()
    weight = (est.pi[np.arange(p)[:, None], est.pos[:, eligible] % 8] * est.amp[:, eligible]**2).ravel()
    result = np.full((2, est.n), -1, dtype=int)
    for row in result:
        largest = np.full(est.n, -np.inf)
        np.maximum.at(largest, pos, weight)
        at = np.flatnonzero((weight == largest[pos]) & (weight >= 0))
        indices = np.full(est.n, len(weight))
        np.minimum.at(indices, pos[at], at)
        good = indices != len(weight)
        used = indices[good]
        row[good] = (used // len(eligible))*n + eligible[used % len(eligible)]
        weight[used] = -1.
    return result


def collider(est, best, p):
    physical = est.pos[p]
    width = est.pos.shape[1]
    incidence = best[0, physical]
    incidence = np.where(incidence//width == p, best[1, physical], incidence)
    exists = incidence >= 0
    q, j = divmod(np.maximum(incidence, 0), width)
    group = physical % 8
    rho = (1-1/est.P)*est.pi[q, group] / (est.sums[group]-est.pi[p, group])
    u = np.where(exists, np.minimum(1., (est.h-1)*rho), 0.)
    return u, np.where(exists, est.amp[q,j], 0.)


def log_density(x, u, a, variance):
    with np.errstate(divide='ignore'):
        central = np.log1p(-u) - x*x/(2*variance)
        side = np.log(u/2.)
    return np.logaddexp(central, np.logaddexp(side-(x-a)**2/(2*variance), side-(x+a)**2/(2*variance)))


def demap(est, best, p):
    mean, total = moments(est, p)
    u, a = collider(est, best, p)
    variance = total - u*a*a
    if np.min(variance) < est.noise - 1e-12:
        raise ArithmeticError('Mixture residual variance fell below thermal noise')
    x = est.raw[est.pos[p]] - mean
    target = est.amp[p]
    return log_density(x-target, u, a, variance) - log_density(x+target, u, a, variance)


def finite():
    from chip import HeldChip
    pos = np.array([[0,2,4],[0,3,4],[1,2,4],[1,5,6],[6,7,8]])
    a = np.arange(1,16).reshape(5,3)/12
    fixed = np.array([True,False,False])
    raw = np.linspace(-1.,1.,9)
    cases = 0
    for h in (2,5,11):
        est = HeldChip(pos,a,fixed,9,raw,.2,h)
        best = candidates(est)
        for p in range(len(pos)):
            m, v = moments(est,p)
            chosen = demap(est,best,p)
            for j, i in enumerate(pos[p]):
                others = [(est.pi[q,i%8]*a[q,k]**2,q,k) for q,k in np.argwhere(pos==i) if q!=p and not fixed[k]]
                _, q, k = max(others,default=(-1,0,0),key=lambda t:(t[0],-t[1],-t[2]))
                rho = (1-1/est.P)*est.pi[q,i%8]/(est.sums[i%8]-est.pi[p,i%8])
                u = min(1.,(h-1)*rho) if others else 0.
                probs = np.array([u/2,1-u,u/2])
                atoms = a[q,k]*np.array([-1.,0.,1.])
                variance = v[j] - probs@(atoms**2)
                active = probs > 0
                def density(candidate):
                    return logsumexp(np.log(probs[active]) - (raw[i]-m[j]-candidate-atoms[active])**2/(2*variance))
                np.testing.assert_allclose(chosen[j], density(a[p,j])-density(-a[p,j]), atol=1e-12)
                np.testing.assert_allclose(variance + probs@(atoms**2), v[j])
                cases += 1
    return cases
