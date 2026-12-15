"""Change the top of a fixed packet-energy table, preserving its total energy and every lower entry."""
import numpy as np
from scipy.optimize import brentq


def refine(energy, top, groups, noise=.28, cap=np.inf):
    # Use exactly the available integer prefixes. Equalize ideal suffix-stage ratios.
    start = len(energy)-top
    sizes = np.array([len(x) for x in np.array_split(np.arange(top), groups)])
    p = sizes/len(energy)
    lower = noise+energy[:start].sum()/len(energy)
    upper = noise+energy.mean()
    levels = []
    for i in range(groups):
        ratio = brentq(lambda t: upper*np.prod(1-t*p[i:])-lower, 0., 1./p[i:].max())
        if ratio*upper <= cap:
            before = upper*np.cumprod(np.r_[1.,1.-ratio*p[i:-1]])
            levels.extend(ratio*before)
            break
        levels.append(cap)
        upper -= cap*p[i]
    new = np.r_[energy[:start], np.repeat(levels, sizes)[::-1]]
    if np.min(np.diff(new)) < 0. or abs(new.mean()-1.) > 5.e-14:
        raise ArithmeticError("Refinement violates ordering or normalization")
    return new


def levels(profile, prior):
    if profile == "paper300":
        e = np.array([.50, .92, 1.58])[np.searchsorted(np.unique(prior), prior)]
        return e/e.mean()
    if profile in ("split2", "split4"):
        return refine(prior, np.count_nonzero(prior == prior.max()), int(profile[-1]))
    if profile == "slope":
        return refine(prior, np.count_nonzero(prior > prior.min()), 6)
    if profile == "capped":
        from blind import radio
        return refine(prior, np.count_nonzero(prior > prior.min()), 6, cap=radio.LEVELS[-1])
    raise ValueError(profile)


if __name__ == "__main__":
    from blind import power
    prior = power.powers("new")
    for name in ("new", "original", "split2", "split4", "slope", "capped", "paper300"):
        e = power.powers(name) if name in ("new", "original") else levels(name, prior)
        x, counts = np.unique(e, return_counts=True)
        tail = np.cumsum(counts*x)/len(e)
        print(name, counts, np.round(x, 5), "mean", e.mean(), "peak/mean dB", 10*np.log10(x.max()))
        for noise in (.21, .28, .37):
            print(noise, np.round(x/(noise+tail), 4))
