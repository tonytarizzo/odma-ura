"""Maximize a common fraction of several ideal ordered-cancellation designs, over an entire noise interval."""
import numpy as np
from scipy.optimize import brentq


def suffix(x):
    return np.cumsum(x[..., ::-1], axis=-1)[..., ::-1]


def balanced(counts, n=30000, m=256):
    """Exact site degrees. Every contiguous union of classes is as balanced as its integer mean allows."""
    total = np.cumsum(np.r_[0, counts])*m
    return np.diff((total[:, None]+np.arange(n))//n, axis=0)


def gram(degree):
    w = degree/degree.mean(axis=1, keepdims=True)
    return w@w.T/w.shape[1]


def realize(seed, counts, n=30000, m=256):
    """Randomized row construction with the required column sums, returned in weak-to-strong order."""
    from contact import deal
    rng = np.random.default_rng([50141, seed])
    at = np.empty((sum(counts), m), int)
    end, sites = len(at), np.arange(n)
    for size, d in zip(counts, balanced(counts, n, m)):
        raw = deal(sites, np.full(size, m), rng)
        rank = np.argsort(np.bincount(raw, minlength=n))
        perm = np.empty(n, int)
        perm[rank] = np.argsort(d)
        at[end-size:end] = perm[raw].reshape(size, m)
        end -= size
    at.sort(axis=1)
    if np.any(np.diff(at, axis=1) == 0):
        raise ArithmeticError("Repeated site")
    return at


def solve(p, ref, noise, B=None):
    """Rows of ref are normalized energies from strongest to weakest, all using the same fractions p."""
    p, ref, noise = map(lambda x: np.asarray(x, float), (p, ref, noise))
    if not (np.all(p > 0) and abs(p.sum()-1.) < 1e-12 and np.all(ref > 0) and np.allclose(ref@p, 1., rtol=0, atol=1e-12)):
        raise ValueError("Expected positive class sizes and unit mean energy")
    if len(noise) != 2 or not 0 < noise[0] <= noise[1]:
        raise ValueError("Expected an ordered positive noise interval")
    levels = noise[:, None, None]
    target = np.max(ref/(levels+suffix(ref*p)), axis=1)
    if B is None:
        B = np.ones((len(p), len(p)))
    if np.any(np.max(target, axis=0)*p*np.diag(B) >= 1.):
        raise ValueError("Endpoint targets outside supported bracketing range")

    def required(gamma):
        # At a fixed downstream energy the requirement is fractional linear in noise for each reference.
        b = p*target*gamma
        e, active = np.empty_like(p), np.empty(len(p), int)
        for j in reversed(range(len(p))):
            tail = B[j, j+1:]@(p[j+1:]*e[j+1:])
            need = (noise+tail)*b[:, j]/(1.-b[:, j]*B[j, j])
            active[j] = np.argmax(need)
            e[j] = need[active[j]]/p[j]
        return p@e, e, active

    gamma = brentq(lambda g: required(g)[0]-1., 0., 1.+1.e-12, xtol=2.e-15)
    _, e, active = required(gamma)
    b = p*target[active, np.arange(len(p))]*gamma
    c = np.empty_like(p)
    for j in range(len(p)):
        c[j] = (1.+c[:j]@B[:j, j])*b[j]/(1.-b[j]*B[j, j])
    if abs(c@noise[active]-1.) > 1.e-11:
        raise ArithmeticError("Dual identity failed")
    if np.any(np.diff(e) > 0.) or e[0] > ref.max()+1.e-11 or np.any(np.diff(c/p) < 0.):
        raise ValueError("No sorted, peak-limited certificate from this sufficient condition")
    return gamma, e, active, c


def energy_penalty(p, ref, low, B=None):
    """Minimize a common Eb/N0 offset instead of a common loss of stage ratio. Cover [low, infinity)."""
    if B is None:
        B = np.ones((len(p), len(p)))
    target = np.max(ref/(low+suffix(ref*p)), axis=0)
    b = p*target
    if np.any(b*np.diag(B) >= 1.):
        raise ValueError("Impossible stage target")
    mass, dual = np.zeros_like(p), np.zeros_like(p)
    for j in reversed(range(len(p))):
        mass[j] = (low+B[j]@mass)*b[j]/(1.-b[j]*B[j, j])
    for j in range(len(p)):
        dual[j] = (1.+dual@B[:, j])*b[j]/(1.-b[j]*B[j, j])
    factor = mass.sum()
    e = mass/(p*factor)
    if np.any(np.diff(dual/p) < 0) or np.any(np.diff(e) > 0) or e[0] > ref.max() or np.min(factor*e-ref) < -1.e-12:
        raise ValueError("The low-noise certificate does not cover this family")
    if abs(low*dual.sum()-factor) > 1.e-12:
        raise ArithmeticError("Dual mismatch")
    return factor, e, dual


def adaptive(p, ref, noise):
    """Lowest cost of matching all ideal stages at a *known* operating point. Diagnostic transmitter only."""
    b = p*np.max(ref/(noise+suffix(ref*p)), axis=0)
    f = noise*(1./np.prod(1.-b)-1.)
    e = (noise+f)*b*np.r_[1., np.cumprod(1.-b[:-1])]/(p*f)
    if np.any(np.diff(e) > 0) or e[0] > ref.max()+1.e-12 or abs(p@e-1.) > 1.e-11:
        raise ValueError("Invalid pointwise powers")
    return f, e


def unaware(p, ref, noise, B=None):
    """Minimize the worst energy penalty against a table that knows both load and noise."""
    if B is None:
        B = np.ones((len(p), len(p)))
    b = np.max(p*ref/(noise[:, None, None]+suffix(ref*p)), axis=1)
    normalized = np.array([l/adaptive(p, ref, l)[0] for l in noise])
    # At each endpoint t is the best stage ratio. Absolute powers pay for the oracle's normalized noise.
    # On the stated interval the oracle's normalized noise is convex, so these constraints suffice.
    mass, dual = np.zeros_like(p), np.zeros_like(p)
    active = np.zeros(len(p), int)
    for j in reversed(range(len(p))):
        need = (normalized+B[j]@mass)*b[:, j]/(1.-B[j, j]*b[:, j])
        active[j] = need.argmax()
        mass[j] = need.max()
    for j, i in enumerate(active):
        dual[j] = b[i, j]*(1+dual@B[:, j])/(1.-B[j, j]*b[i, j])
    ratio = mass.sum()
    e = mass/(ratio*p)
    if np.any(np.diff(dual/p) < 0) or np.any(np.diff(e) > 0) or e[0] > ref.max() or abs(dual@normalized[active]-ratio) > 1.e-12:
        raise ArithmeticError("Endpoint dual or peak check failed")
    return ratio, e, active, dual


def free(p, ref, low):
    """Allow the three class fractions to vary. Keep the reference stage targets fixed."""
    t, s = np.max(ref/(low+suffix(ref*p)), axis=0), ref.max(0)
    x, q = s.copy(), p.copy()
    q[2] = 1/t[2]-low/s[2]
    q[1] = 1/t[1]-(low+q[2]*s[2])/s[1]
    q[0] = 1.-q[1:].sum()
    x[0] = t[0]*(low+q[1:]@s[1:])/(1.-t[0]*q[0])
    b = np.r_[t[0], (1.-x[1:]/x[:-1])/q[1:]]
    factor = q@x
    assert (q > 0.).all() and np.all(x >= s) and x[0]/factor <= ref.max() and np.all(np.diff(x) < 0.)
    assert np.all((b > 0.) & (b <= t)) and b[0]/b[1] < 1.02 and b[2]/b[1] > .65
    assert 4*b[2]*(1.-q[1]*b[1]) > b[1]
    return factor, q, x/factor, b


def quantized(p, ref, low):
    """A feasible upper bound with integer class sizes and exactly balanced contiguous unions."""
    counts = np.rint(32768*free(p, ref, low)[1]).astype(int)
    q = counts/32768
    t, s = np.max(ref/(low+suffix(ref*p)), axis=0), ref.max(0)
    B = gram(balanced(counts))
    mass = np.zeros_like(q)
    for j in reversed(range(len(p))):
        mass[j] = q[j]*max(s[j], t[j]*(low+B[j]@mass)/(1.-t[j]*q[j]*B[j, j]))
    return mass.sum(), counts, mass/(q*mass.sum())


def equal_stages(noise, peak=1.44):
    """Three exactly equal classes, uniform contact. Use only the common stage target and a peak."""
    lo, hi = noise
    if not (1. < peak < 3. and 0. < lo <= hi):
        raise ValueError("Expected an interior peak and positive noise interval")
    # The strong term of the geometric solution first reaches the peak at this noise.
    r = (peak+np.sqrt(peak*(12.-3.*peak)))/(2.*(3.-peak))
    knee = 1./(r**3-1.)
    nodes = np.unique([lo, np.clip(knee, lo, hi), hi])
    target = np.minimum(3.*(1.-np.cbrt(nodes/(1.+nodes))), peak/(1.+nodes))
    if knee >= hi:
        # The first stage alone forces f >= 1. The knee allocation meets every later constraint.
        return 1., 3.*knee*(r-1.)*r**np.array([2, 1, 0]), nodes, target
    mass = np.zeros(3)
    for j in reversed(range(3)):
        mass[j] = np.max((nodes+mass.sum())*target/(3.-target))
    f = mass.sum()
    e = 3.*mass/f
    if e[0] > peak+1.e-12 or np.any(np.diff(e) > 0.):
        raise ValueError("Peak or order constraint requires a constrained solve")
    return f, e, nodes, target


def onset(levels):
    """Largest noise ratio at which the strong stage limits all stages. Equal class fractions, weak first."""
    energy = np.asarray(levels, float)
    if np.any(np.diff(energy) <= 0) or not np.isclose(energy.mean(), 1.):
        raise ValueError("Expected sorted unit-mean powers")
    x, peak = energy[:-1], energy[-1]
    return (x-peak*np.cumsum(x)/len(energy))/(peak-x)


def paper_comparison():
    # Approximate operating points from Figure 3, used only to illustrate the ideal ratio.
    table = [(150, 1., [.87, 1.13]), (200, 1.8, [.73, 1.27]), (250, 2.7, [.64, .92, 1.44]), (300, 3.7, [.5, .92, 1.58])]
    for k, db, levels in table:
        m = len(levels)
        l = 150/((k-1)*10**(db/10))
        r = (1.+1./l)**(1./m)
        print("Geometric, weak first", k, db, m*l*(r-1.)*r**np.arange(m))
        print("Peak bottleneck begins at dB", 10*np.log10(150/((k-1)*min(onset(levels)))),
              "stage ratios relative to strong", (levels/(l+np.cumsum(levels)/m))*(1.+l)/levels[-1])
    p, ref, noise = design()
    _, fixed, _, _ = unaware(p, ref, noise)
    f, e, nodes, target = equal_stages(noise)
    print("Equal-stage fixed", e, "dB", 10*np.log10(f), "noise", nodes)
    for a in (e, np.array([1.44, .92, .64]), fixed/fixed.mean()):
        cost = nodes/np.min(a/target[:, None]-suffix(a/3), axis=1)
        print("Common-stage penalty, dB", a, 10*np.log10(cost))
    for l in [*noise, 150/(249*10**.22)]:
        q = np.max(ref/(l+suffix(p*ref)), axis=0)
        oracle = adaptive(p, ref, l)[0]
        for a in (ref[0], fixed):
            cost = l/np.min(a/q-suffix(p*a))
            print("Historical-stage penalty above informed, dB", l, a, 10*np.log10(cost/oracle))


def design():
    from power import powers
    old, new = [np.unique(powers(profile), return_counts=True) for profile in ("original", "new")]
    if not np.array_equal(old[1], new[1]):
        raise ValueError("References need common fractions")
    p = old[1][::-1]/old[1].sum()
    ref = np.stack([old[0], new[0]])[:, ::-1]
    noise = 150/((np.array([320, 200])-1)*10.**np.array([.35, .18]))
    return p, ref, noise


if __name__ == "__main__":
    paper_comparison()
    p, ref, noise = design()
    g, levels, active, c = solve(p, ref, noise)
    print("noise", noise, "p", p, "references", ref)
    print("best fraction", g, "strong to weak", levels, "binding noise", noise[active], "dual/p", c/p)
    B = gram(balanced(np.rint(32768*p).astype(int)))
    for k, db in [(200, 1.8), (225, 1.9), (250, 2.2), (275, 2.5), (300, 3.), (320, 3.5)]:
        l = 150/((k-1)*10**(db/10))
        f, e = adaptive(p, ref, l)
        print("oracle", k, db, l, 10*np.log10(f), e)
    for contact in (None, B):
        ratio, e, act, dual = unaware(p, ref, noise, contact)
        print("fixed vs oracle", 10*np.log10(ratio), e, act, dual/p)
    for method in (free, quantized):
        value, *data = method(p, ref, noise[0])
        print(method.__name__, 10*np.log10(value), *data)
    gamma, finite, bind, dual = solve(p, ref, noise, B)
    print("finite", gamma, finite, noise[bind], dual/p, "excess", np.triu(B-1.)@(p*finite))
    target = np.max(ref/(noise[0]+suffix(p*ref)), axis=0)
    for contact in [np.ones_like(B), B]:
        f, e, d = energy_penalty(p, ref, noise[0], contact)
        print("ideal Eb/N0 cost", f, 10*np.log10(f), e, "dual/p", d/p)
        for design_e in [*ref, levels, e]:
            allowance = design_e/target-np.triu(contact)@(p*design_e)
            print("penalty", 10*np.log10(np.max(noise[0]/allowance)))
    for e in [*ref, levels]:
        ratio = e/(noise[:, None]+suffix(p*e))
        target = np.max(ref/(noise[:, None, None]+suffix(p*ref)), axis=1)
        print(e, "fractions at endpoints", ratio/target)
