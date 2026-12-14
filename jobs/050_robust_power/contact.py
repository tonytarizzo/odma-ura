"""Mean rival energy under ideal removal of whole classes. All designs use a public fixed mask bank."""
import numpy as np


def chain(mass, relief):
    """Sharp cost in the real relaxation. Classes run from first to last. The last bears the cost."""
    a, r = np.asarray(mass, float), np.asarray(relief, float)
    if a.ndim != 1 or len(a) < 2 or r.shape != (len(a)-1,) or not np.isfinite(r).all() or not (a > 0).all():
        raise ValueError("Expected one more positive class mass than relief target")
    s = np.zeros(len(a)+1)
    for j, value in enumerate(a[:-1]*r):
        s[j] = max(s[j], np.sqrt(max(value, 0.)))
        if s[j]:
            s[j+1] = max(0., s[j]+value/s[j])
    return s[-2]**2/a[-1], (s[:-1]-s[1:])/a


def stages(energy, pieces, first, fraction):
    """Split the highest class into equal starting groups followed by the rest and the lower classes."""
    if first % pieces or not 0 < fraction < 1:
        raise ValueError("Need equal groups and two nonempty pools")
    e, n = np.unique(energy, return_counts=True)
    if not 0 < first < n[-1]:
        raise ValueError("Start with a proper subset of the peak class")
    n[-1] -= first
    counts = np.r_[[first//pieces]*pieces, n[::-1]]
    levels = np.r_[[e[-1]]*pieces, e[::-1]]
    mass = counts*levels/len(energy)
    relief = np.r_[np.cumsum(mass[:pieces][::-1])[::-1], np.zeros(len(e)-1)]
    cost, coeff = chain(mass, relief)
    # H is negative on the first pool and has variance one. A negative coefficient favors that pool.
    prob = fraction-np.sqrt(fraction*(1-fraction))*coeff
    if np.any(prob < -1e-12) or np.any(prob > 1.+1e-12):
        raise ValueError("The two-pool construction is infeasible")
    return counts, mass, relief, cost, np.clip(prob, 0., 1.)


def deal(pool, lengths, rng):
    """Every site receives floor or ceil of its class-average degree. Repair only cross-permutation repeats."""
    n, totals = len(pool), np.cumsum(lengths)
    width = lengths.max()
    if width > n//2:
        raise ValueError("Pool too small for single-boundary repair")
    out = np.empty(totals[-1], int)
    for j in range(0, len(out), n):
        order = rng.permutation(pool)
        i = np.searchsorted(totals, j, side="right")
        start, stop = (totals[i-1] if i else 0), totals[i]
        if start < j:
            left, k = out[start:j], stop-j
            # The swap preserves occupancy and every earlier completed row.
            bad = np.flatnonzero(np.isin(order[:k], left))
            if len(bad):
                right = order[k:2*width]
                donors = k+np.flatnonzero(~np.isin(right, left))[:len(bad)]
                order[bad], order[donors] = order[donors], order[bad]
        length = min(n, len(out)-j)
        out[j:j+length] = order[:length]
    return out


def corrected(counts, a, r, f, n, m):
    """Pay for integer column degrees. The remaining rounding error is explicitly checked."""
    units = n/(m*counts)
    need = r+a[:-1]*units[:-1]**2/4+1.e-5
    s = np.zeros(len(counts)+1)
    s[0] = max(need)*np.sqrt(f/(1-f))
    for j, cost in enumerate(a[:-1]*need):
        s[j] = max(s[j], np.sqrt(cost))
        s[j+1] = s[j]+cost/s[j]
    prob = f+np.sqrt(f*(1-f))*np.diff(s)/a
    if prob.min() < -1e-12 or prob.max() > 1.+1e-12:
        raise ValueError("Required concentration is infeasible")
    prob = np.rint(prob*counts*m)/(counts*m)
    coeff = (f-prob)/np.sqrt(f*(1-f))
    projection = coeff*np.cumsum((coeff*a)[::-1])[::-1]
    if np.any(projection[:-1]+a[:-1]*units[:-1]**2/4 > -r):
        raise ArithmeticError("Degree correction failed the target")
    return prob


def bank(seed, energy, pieces, first=1200, neutral=False, n=30000, m=256):
    step = pieces+1
    if n % step:
        raise ValueError("Expected integral pool size")
    counts, mass, r, _, _ = stages(energy, pieces, first, 1/step)
    prob = np.full(len(counts), 1/step) if neutral else corrected(counts, mass, r, 1/step, n, m)
    rng = np.random.default_rng([50081, seed])
    pool = np.arange(n)
    pools = pool[pool % step == 0], pool[pool % step != 0]
    at = np.empty((len(energy), m), dtype=int)
    used = np.zeros(n)
    perm = np.empty(n, int)
    top = 0
    for size, q, a in zip(counts[::-1], prob[::-1], mass[::-1]):
        rows = at[top:top+size]
        top += size
        cut, extra = divmod(round(size*m*q), size)
        lengths = np.full(size, cut)
        lengths[rng.permutation(size)[:extra]] += 1
        left = np.arange(m) < lengths[:, None]
        rows[left] = deal(pools[0], lengths, rng)
        rows[~left] = deal(pools[1], m-lengths, rng)
        degree = np.bincount(rows.ravel(), minlength=n)
        # Put the ceiling-degree sites on the least loaded columns in each pool.
        for ids in pools:
            ids = rng.permutation(ids)
            order = ids[np.argsort(used[ids], kind="stable")]
            perm[ids[np.argsort(-degree[ids], kind="stable")]] = order
        rows[:] = perm[rows]
        used[perm] += a*degree/size
    at.sort(axis=1)
    if np.any(np.diff(at, axis=1) <= 0):
        raise AssertionError("Repeated site")
    return at


def densities(at, n, counts):
    m = at.shape[1]
    out = []
    end = len(at)
    for count in counts:
        degree = np.bincount(at[end-count:end].ravel(), minlength=n)
        out.append(degree*(n/(count*m)))
        end -= count
    if end:
        raise ValueError("Counts must partition the dictionary")
    return np.stack(out)


def excess(w, mass):
    z = w-1.
    residual = np.cumsum((mass[:, None]*z)[::-1], axis=0)[::-1]
    return np.mean(z*residual, axis=1)


def diagnostic(energy, pieces, first):
    counts, a, r, cost, prob = stages(energy, pieces, first, 1/(pieces+1))
    w = densities(bank(5000081, energy, pieces, first), 30000, counts)
    assert np.all(excess(w, a)[:-1] <= -r)
    print("groups", pieces, "sizes", counts, "targets", r, "ideal pool", prob)
    print("actual pool", corrected(counts, a, r, 1/(pieces+1), 30000, 256))
    print("relaxed optimum", cost, "real excess", excess(w, a))


if __name__ == "__main__":
    from power import powers
    for pieces in (1, 2, 4, 9):
        diagnostic(powers("new"), pieces, 1200 if pieces != 9 else 1197)
