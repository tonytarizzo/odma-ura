"""One-sided evidence against an accepted word. Large positive values favor rechecking."""
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr
from receiver import radio
from residual import subtract


@lru_cache(maxsize=16)
def cutoff(n=255, offset=1., alpha=.001, users=320):
    """Upper threshold for a sum of positive parts of shifted unit normals."""
    def level(t):
        logmgf = np.logaddexp(log_ndtr(offset), t*t/2-offset*t+log_ndtr(t-offset))
        return (n*logmgf+np.log(users/alpha))/t
    return minimize_scalar(level, bounds=(1.e-4, 5.), method="bounded").fun


def features(obs, action, offset=1.):
    m = obs.model
    y = subtract(obs, action)
    words = list(action.elements())
    p, x = map(np.stack, zip(*(m.symbols(w) for w in words)))
    at = m.positions[p]
    sigma = np.sqrt(obs.noise_var)
    u = -y[at]*np.sign(x)/sigma
    clipped = np.maximum(0., u[:, 1:]-offset)
    pos = clipped.sum(1)
    total = np.sum(u, axis=1)/np.sqrt(x.shape[1])
    var = np.maximum(obs.noise_var, y@y/m.n)
    v = u*sigma/np.sqrt(var)
    scaled = np.maximum(0., v[:, 1:]-offset).sum(1)
    return words, y, dict(score=pos, anti=total, scaled=scaled, energy=(v**2).sum(1))


def screen(obs, action):
    if not action:
        return [], 0.
    words, r, stats = features(obs, action)
    scale = float(r@r-obs.noise_var*len(r))
    return [dict(word=w, **{k: float(v[i]) for k, v in stats.items()}) for i,w in enumerate(words)], scale
