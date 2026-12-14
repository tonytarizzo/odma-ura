"""One extra occupancy update from tag-conditioned physical magnitude likelihoods."""
import math
import numpy as np
from scipy.special import expit

from framework.polar_held_interference import HeldResourceMoments


def shift_occupancy(scores, h):
    p = len(scores)
    expected = -p * np.expm1(h*np.log1p(-1/p))
    weights = np.empty_like(scores)
    for group, score in enumerate(scores.T):
        low, high = -np.max(score)-60., -np.min(score)+60.
        for _ in range(50):
            mid = (low+high)*.5
            if expit(score+mid).sum() < expected:
                low = mid
            else:
                high = mid
        weights[:,group] = expit(score+(low+high)*.5)
        if abs(weights[:,group].sum()-expected)>1e-7:
            raise ArithmeticError("Occupancy mismatch")
    return weights


def folded_terms(field, quadratic, constant):
    terms = np.logaddexp(field,-field)-math.log(2.)
    terms[:,constant] = field[:,constant]
    return terms-quadratic


def conditional_update(model, *, update=True):
    pos, amp, constant = model.pos, model.amp, model.constant
    scores = np.empty((model.P,8)) if update else None
    ranks = np.empty(model.P)
    for low in range(0,model.P,128):
        high = min(low+128,model.P)
        p = np.arange(low,high)
        at, a = pos[low:high], amp[low:high]
        group = at%8
        weight = model.pi[p[:,None],group]
        other = (1-1/model.P)/(model.sums[group]-weight)
        own = 1/model.P-other*weight
        mean = other*model.mean[at]+own*a*constant
        second = other*model.energy[at]+own*a**2
        v = model.noise+(model.h-1)*(second-mean**2)
        terms = folded_terms(a*(model.raw[at]-(model.h-1)*mean)/v, a**2/(2*v), constant)
        full = terms.sum(axis=1)
        ranks[low:high] = full
        if update:
            for g in range(8):
                scores[low:high,g] = full-np.sum(terms,axis=1,where=group==g)
    if update:
        model.pi = shift_occupancy(scores,model.h)
        model.sums = model.pi.sum(axis=0)
        model.energy.fill(0.)
        model.mean.fill(0.)
        for low in range(0,model.P,128):
            high = min(low+128,model.P)
            at, a = pos[low:high], amp[low:high]
            w = model.pi[np.arange(low,high)[:,None],at%8]
            np.add.at(model.energy,at.ravel(),(w*a*a).ravel())
            np.add.at(model.mean,at[:,constant].ravel(),(w[:,constant]*a[:,constant]).ravel())
    return ranks


def scalar_scores(s):
    m = s.model
    variance = s.noise_var+(s.k-1)/m.n
    constant = np.asarray(m.keys,dtype=object)==0
    scores = np.empty(m.p)
    for low in range(0,m.p,128):
        high = min(low+128,m.p)
        a = m.amplitudes[low:high]
        scores[low:high] = folded_terms(a*s.y[m.positions[low:high]]/variance,a*a/(2*variance),constant).sum(axis=1)
    return scores
