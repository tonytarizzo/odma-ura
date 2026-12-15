"""One-sided evidence against an accepted word. Large positive values favor rechecking."""
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtri
from receiver import radio
from residual import subtract


@lru_cache(maxsize=16)
def cutoff(n=255, offset=1., alpha=.001, users=radio.MAX_K):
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


def correct(obs, action, budget=0, *, code_at=None):
    """Single review. Only accept CRC-valid, strictly energy-improving same-placement swaps."""
    from copy import copy
    if not action:
        return action, dict(flags=0, calls=0, swaps=[])
    model = obs.model
    if model.code.n != 256 or model.code.crc_bits != 16 or obs.slots:
        raise ValueError("Expected pilot-free 256 with a known first sign")
    code = copy(model.code)
    code.list_size = 128
    words, r, values = features(obs, action)
    eligible = np.flatnonzero(values["scaled"] >= cutoff())
    keep = action.copy()
    swaps = []
    if budget:
        order = np.argsort(-values["scaled"], kind="stable")[:len(eligible)+budget]
        threshold = -ndtri(.001/(radio.MAX_K*(2**model.b-1)))
    else:
        order = eligible[np.argsort(-values["scaled"][eligible], kind="stable")]
    for step, i in enumerate(order):
        w = words[i]
        p, x = model.symbols(w)
        if code_at is not None:
            code = code_at(p)
        at = model.positions[p]
        v = max(obs.noise_var, r@r/model.n)
        u = r[at]+x
        llr = 2*model.amplitudes[p]*u/v
        llr[0] = 1024.
        data, _ = code.decode_list(llr)
        if not len(data):
            continue
        other = model.word(p, data[0])
        new = u-model.symbols(other)[1]
        if other == w or new@new >= r[at]@r[at]:
            continue
        if step >= len(eligible):
            delta = r[at]-new
            if r[at]@delta <= threshold*np.sqrt(obs.noise_var*(delta@delta)):
                continue
        r[at] = new
        keep[w] -= 1
        keep[other] += 1
        swaps.append((w, other))
    return +keep, dict(flags=len(eligible), calls=len(order), swaps=swaps)


def certificates(obs, action, word, maximum=10):
    """Lower scores for every budget of unmodeled copies. See the contamination theorem."""
    model = obs.model
    y = subtract(obs, action)
    p, x = model.symbols(word)
    at = model.positions[p, 1:]
    sd = np.sqrt(obs.noise_var)
    costs = np.maximum(-np.sign(x[1:])*y[at]/sd-1., 0.)
    # Tag collision budget zero or one. Contributions on a repeated site add before clipping.
    edges = np.full(model.n, -1, int)
    edges[at] = np.arange(len(at))
    overlap = edges[model.positions]
    i, j = np.nonzero((overlap >= 0) & (np.arange(model.p)[:, None] != p))
    sites = overlap[i, j]
    own = np.sign(x[1:])[sites]
    size = model.amplitudes[i, j]/sd
    # A missed word has positive polarity on site zero. An extra word enters with negative polarity.
    m = size*((j != 0) | (own < 0))
    e = size*((j != 0) | (own > 0))
    lower = []
    for extra in (0, 1):
        remaining = np.maximum(0., costs-extra*np.abs(x[1:])/sd)
        gain = max(np.bincount(i, np.minimum(remaining[sites], a), minlength=model.p).max() for a in (m, e))
        lower.append(np.maximum(0., remaining.sum()-gain*np.arange(maximum+1)))
    return np.stack(lower)


def extend(obs, action, calls, budget=12):
    fixed, meta = correct(obs, action, budget)
    count = Counter({int(w): n for w, n in calls.items()})
    count[128] += meta["calls"]
    return fixed, dict(count), meta
