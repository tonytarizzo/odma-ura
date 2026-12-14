"""First proposal on an isolated support with a mask genie. No estimate of full-system error.
Only the tagged user's chips may be observed. All other active masks, not their payloads, are revealed.
"""
from argparse import ArgumentParser
from itertools import combinations, product
from math import comb
from time import perf_counter

import numpy as np
from scipy.special import betainc, expit, ndtr

from power import powers, radio, paired, SIZE

N, M, B = 30000, 256, 85
LISTS = (1, 128)
STEP = .20


def projection_error(code):
    """No dependency of at most 6 variable rows implies a packing bound on all larger checks."""
    g = code.encode(np.eye(B, dtype=np.uint8)).T
    assert not g[0].any()
    samples = np.random.default_rng(504009).integers(2, size=(64, B), dtype=np.uint8)
    np.testing.assert_array_equal(code.encode(samples), (samples@g.T) % 2)
    # A collision-free binary projection of triple sums suffices for the original 85-bit rows.
    v = np.zeros(len(g), np.uint64)
    for j, x in enumerate(np.random.default_rng(5041).bit_generator.random_raw(B)):
        v ^= g[:, j].astype(np.uint64)*x
    i, j = np.triu_indices(M, k=1)
    z = np.concatenate([v[h]^v[i[j<h]]^v[j[j<h]] for h in range(2, M)])
    assert len(z) == comb(M, 3) == len(np.unique(z))
    hit, bound = 1., 0.
    for r in range(1, M):
        hit *= (M+1-r)/(N+1-r)
        if r >= 7:
            bound += hit*comb(M-1, r-3)/comb(r, 3)
    return bound


def occupancy(rng, n, k):
    """Random sorted supports, conditional on a unique tagged prefix. Rival occurrences can repeat."""
    # Draw minimum sites directly, then sample hypergeometric intersections of variable sites.
    sites = np.stack([np.sort(rng.choice(N, M, replace=False)) for _ in range(n)]) + N*np.arange(n)[:, None]
    labels = rng.integers(SIZE-1, size=(n, k-1))+(SIZE-1)*np.arange(n)[:, None]
    ids, copies = np.unique(labels, return_counts=True)
    sample, prefix = divmod(ids, SIZE-1)
    cdf = 1.-np.cumprod(1.-M/np.arange(N, M-1, -1))
    first = cdf.searchsorted(rng.random(len(ids)))
    start = np.maximum(1, sites.ravel().searchsorted(first+N*sample, side="right")-M*sample)
    h = rng.hypergeometric(M-start, N-first-1-(M-start), M-1)
    # Columns chosen without replacement within each intersection.
    used = np.full((len(ids), h.max(initial=0)), -1, dtype=int)
    for j in range(used.shape[1]):
        idx = np.flatnonzero(h > j)
        while len(idx):
            loc = rng.integers(start[idx], M)
            used[idx, j] = loc
            idx = idx[(loc[:, None] == used[idx, :j]).any(1)]
    row, col = np.nonzero(used >= 0)
    at = (M-1)*sample[row]+used[row, col]-1
    return at, prefix[row], copies[row]


def fields(y, hist, energy, tag, thermal):
    """Exact scalar BMS log odds at every tagged position. Omit the tag's fixed first sign."""
    h = hist.reshape(-1, len(energy))
    a = np.sqrt(energy)
    u = np.sqrt(tag)
    y = y.ravel()
    keys = h @ ((h.max()+1)**np.arange(len(energy)))
    order = np.argsort(keys, kind="stable")
    llr = np.empty_like(y)
    for ids in np.split(order, np.flatnonzero(np.diff(keys[order]))+1):
        count = h[ids[0]]
        shifts, prob = np.array([0.]), np.array([1.])
        for c, amp in zip(count, a):
            if c:
                shifts = np.add.outer(shifts, (2*np.arange(c+1)-c)*amp).ravel()
                prob = np.outer(prob, [comb(c, r)/2**int(c) for r in range(c+1)]).ravel()
        z = y[ids, None]-shifts
        llr[ids] = np.log(np.exp(-.5*(z-u)**2/thermal)@prob)-np.log(np.exp(-.5*(z+u)**2/thermal)@prob)
    assert np.all(np.isfinite(llr))
    return llr.reshape(hist.shape[:2])


def cap(lam, blocks, size):
    """E min(size, Binomial(blocks, t - t^2/2)), with t the capped expected hits per block."""
    t = np.minimum(1., lam/blocks)
    x = t*(1-t/2)
    if size == 1:
        return -np.expm1(blocks*np.log1p(-x))
    return blocks*x*(1-betainc(size-1, blocks-size+1, x)) + size*betainc(size, blocks-size+1, x)


def bounds(weights, p, step, payload=B, lists=LISTS, shift=18):
    """Top-volume converse on upgraded BSCs and common Toeplitz ensemble guarantee on the true channel."""
    scale = np.exp2(len(p)-payload)
    volume = scale*np.asarray(lists)
    # The cheapest len(p)-payload+shift positions alone cover all ranks with positive lower weights.
    end = np.sort(weights)[:len(p)-payload+shift].sum()+1
    count, mass = np.zeros((2, end))
    count[0] = mass[0] = 1.
    for t, q in zip(weights, p):
        if not t:
            count *= 2
            continue
        mass[t:] = (1-q)*mass[t:]+q*mass[:-t]
        mass[:t] *= 1-q
        count[t:] += count[:-t]
    edges = np.r_[0., count.cumsum()]
    assert edges[-1] >= volume.max()*(1-1e-12)
    prior = np.exp(-np.logaddexp(0., -step*weights).sum()-step*np.arange(end))
    take = np.minimum(np.maximum(volume[:, None]-edges[:-1], 0.), count)
    upper = take@prior
    # Average the decreasing rank weights over each tie block under the true posterior.
    average = mass/np.maximum(1., count)
    lower = [average @ np.diff(cap(edges/scale, 1 << shift, size))*scale for size in lists]
    return np.stack((lower, upper))


def quantize(rng, llr, step=STEP):
    """Upgrade the observed reliability by splitting it between adjacent BSC crossover probabilities."""
    a = np.abs(llr)
    p = expit(-a)
    lo = np.floor(a/step).astype(int)
    u, v = expit(-lo*step), expit(-(lo+1)*step)
    return lo+(rng.random(a.shape)*(u-v) < u-p), p


def panel(name, k, db, n, seed, actual, *, only_scl=False):
    levels, sizes = np.unique(powers(name), return_counts=True)
    begin = np.cumsum(sizes)-sizes
    rng = np.random.default_rng(seed)
    therm = 1.28*10**(-db/10.)
    scl = radio.PolarCode(B, M, 16, 128)
    scores = None if only_scl else np.empty((len(levels), n, 2, len(LISTS)))
    hits = np.zeros((len(levels), n, 2))
    for start in range(0, n, 128):
        b = min(n-start, 128)
        at, prefix, copies = occupancy(rng, b, k)
        sign = 2*rng.binomial(copies, .5)-copies
        noise = np.sqrt(therm)*rng.standard_normal(b*(M-1))
        for c, tag in enumerate(levels):
            # Use first prefix of the class as tag by exchangeability. Skip it in the compressed label set.
            cls = np.searchsorted(begin, prefix+(prefix >= begin[c]), side="right")-1
            m = b*(M-1)
            hist = np.bincount(cls*m+at, copies, minlength=m*len(levels)).reshape(-1, b, M-1)
            y = noise + np.sqrt(tag) + np.bincount(at, sign*np.sqrt(levels[cls]), minlength=m)
            llr = fields(y, np.moveaxis(hist.astype(int), 0, -1), levels, tag, therm)
            weights, p = quantize(rng, llr)
            payload = rng.integers(2, size=(b, B), dtype=np.uint8)
            signs = 1.-2.*scl.encode(payload)[:, 1:]
            for i in range(b):
                if not only_scl:
                    scores[c, start+i] = bounds(weights[i], p[i], STEP)
                if start+i < actual:
                    out, _ = scl.decode_list(np.r_[0., llr[i]*signs[i]])
                    correct = (out == payload[i]).all(1)
                    hits[c, start+i] = correct[:1].any(), correct.any()
    return scores, hits[:, :actual]


def small_check(p):
    """Enumerate all two-block binary Toeplitz encoders and all size-eight codes on four bits."""
    def binary(n):
        return np.array(list(product((0, 1), repeat=n)))

    def signs(p):
        return np.where(x, p[None, :], 1-p[None, :]).prod(1)

    x, p = binary(4), np.array(p)
    post = signs(p)
    llr = np.log((1-p)/p)
    lo = np.floor(llr/STEP)
    a, b = expit(-STEP*lo), expit(-STEP*(lo+1))
    weights = lo.astype(int)+x
    expected = signs((a-p)/(a-b)) @ np.stack([bounds(w, p, STEP, 3, [1, 2], 1).ravel() for w in weights])
    lower, upper = expected.reshape(2, 2)
    top = np.sort(post)[::-1].cumsum()[[1, 3]]
    # Uniform shifts make the mean at z=0 equal to the mean over all hard outputs.
    matrix = binary(5)[:, np.arange(4)[:, None]+1-np.arange(2)]
    for t in [matrix, matrix.transpose(0, 2, 1)]:
        for diff in binary(t.shape[2])[1:]:
            out = ((t@diff) % 2) @ (1 << np.arange(t.shape[1]))
            assert np.all(np.bincount(out, minlength=2**t.shape[1]) == len(t)//2**t.shape[1])
    words = (matrix@binary(2).T % 2).transpose(0, 2, 1) @ (1 << np.arange(4)[::-1])
    blocks = (words[:, None, :] ^ np.arange(16)[None, :, None]).reshape(-1, 4)
    images = np.concatenate(np.broadcast_arrays(blocks[:, None, :], blocks[None, :, :]), axis=2)
    exact = 2*np.sort(post[images], axis=2)[:, :, ::-1].mean((0, 1)).cumsum()[:2]
    books = np.array(list(combinations(range(16), 8)))
    shifted = post[books[:, :, None] ^ np.arange(16)]
    optimal = (np.sort(shifted, axis=1)[:, ::-1].sum(2).cumsum(1)/8).max(0)[:2]
    assert np.all(lower <= exact+1e-12) and np.all(exact <= optimal+1e-12)
    assert np.all(optimal <= top+1e-12) and np.all(top <= upper+1e-12)
    for w in weights:
        out = bounds(w, p, STEP, 3, [1, 2], 1)
        cost = x @ w
        q = signs(expit(-w*STEP))
        rank = np.arange(17)/2
        for j in [1, 2]:
            f = 2*np.diff(cap(rank, 2, j))
            d = sum(post[cost == t].mean()*f[np.sort(cost) == t].sum() for t in np.unique(cost))
            np.testing.assert_allclose(out[:, j-1], [d, np.sort(q)[::-1][:2*j].sum()], atol=1e-13)
    print("Small exact check. Lower, ensemble, best code, top volume, upgraded", lower, exact, optimal, top, upper)


def support_check():
    """Enumerate nuisance signs directly, then check the silent-rival likelihood ratio on a tiny bank."""
    hist = np.array([[0, 0], [1, 2], [3, 1], [2, 2]])
    y = np.array([-1.7, .2, .89, -2.5])
    energy, tag, variance = np.array([.64, 1.44]), 1.21, .57
    for val, counts, out in zip(y, hist, fields(y, hist[None], energy, tag, variance)[0]):
        a = np.repeat(np.sqrt(energy), counts)
        shifts = np.array(list(product([-1., 1.], repeat=len(a)))) @ a
        z = val-shifts[:, None]-np.sqrt(tag)*np.array([1., -1.])
        pos, neg = np.exp(-z**2/(2*variance)).sum(0)
        np.testing.assert_allclose(out, np.log(pos/neg), atol=1e-13)

    # Mark each of three labels visible or silent under an independent Bernoulli law.
    d = comb(4, 2)/comb(6, 2)
    distributions = []
    for r in [2, 3]:
        law = np.zeros((4,)*3)
        for labels in product(range(3), repeat=r):
            cnt = np.bincount(labels, minlength=3)
            for silent in product([0, 1], repeat=3):
                a = np.dot(cnt == 1, silent)
                w = 3*a/(r*(4-np.count_nonzero(cnt))*d) if r == 3 else 1
                law[tuple(cnt*(1-np.array(silent)))] += w*d**sum(silent)*(1-d)**(3-sum(silent))/3**r
        distributions.append(law)
    np.testing.assert_allclose(*distributions, atol=1e-13)
    np.testing.assert_allclose(law.sum(), 1.)
    # Prefix-wise uniform choice is valid even when true or reported multiplicities exceed one.
    counts = np.array(list(product(range(3), repeat=4))).reshape(-1, 2, 2)
    truth, decoded = counts[1:, None], counts[None]
    k, h = truth.sum((2, 3)), decoded.sum((2, 3))
    matched = np.minimum(truth, decoded).sum((2, 3))
    success = ((truth*decoded).sum(3)/np.maximum(1, decoded.sum(3))).sum(2)
    repeats = k-np.count_nonzero(truth.sum(3), axis=2)
    cost = np.minimum(.5, k/np.maximum(h, 1))*(h-matched)
    assert np.all(matched-success <= repeats+cost+1e-13)
    print("Exhaustive nuisance signs, silent-rival likelihood ratio and multiset accounting passed")


def gap_endpoint(x, tests):
    """Simultaneous one-sided 95% endpoints for paired means, allowing correlation between tests."""
    # If E X <= m, each independent factor 1+.95(X-m) is nonnegative and has expectation <= 1 for m <= .05.
    assert np.max(np.abs(x)) <= 1.
    lo, hi = np.full(x.shape[1], -1.), np.full(x.shape[1], .05)
    for _ in range(48):
        mid = (lo+hi)/2
        reject = np.log1p(.95*(x-mid)).sum(0) >= np.log(20.*tests)
        lo, hi = np.where(reject, mid, lo), np.where(reject, hi, mid)
    return lo


def silent_cost(k):
    """Unconditional charge for removing one same-prefix packet under the converse.

    For r rival draws from P other labels let D count distinct labels and A count those used once
    whose masks avoid all M tagged sites. W = A P / [r (P-D+1) d] is the likelihood ratio for r-1
    draws on the aggregate tag channel. To see this, condition on r-1 draws and choose the last one
    to be a fresh disjoint rival. Its conditional probability cancels the weight; average over indices.
    The cross terms of E[W^2] condition on r-2 draws and require two fresh, distinct, disjoint-from-tag
    labels. Bound D by the draw count. The cost is at most the TV distance <= sqrt(Var(W))/2.
    """
    r, labels = k-1, SIZE-1
    d = comb(N-M, M)/comb(N, M)
    remaining = labels-r+1
    var = labels/(r*remaining*d)+(r-1)/r*(1+1/remaining)-1
    return np.sqrt(var)/2


def contrast(k, ref, other, unconditional):
    d, u = ref[:, 0], other[:, 1]
    if unconditional:
        # A same-prefix repeat loses the lower guarantee. Under the converse reveal the extra user.
        q0 = (1-1/SIZE)**(k-1)
        q1 = q0*(k-1)/(SIZE-1)
        charge = q1*silent_cost(k)+(1-q0-q1)
        gap = gap_endpoint(q0*d-u, 6)-.003-1e-10-6.36e-6-charge
        print("Unique tag probability, leave-one-out TV, collision charge", q0, silent_cost(k), charge)
        print("All tags 95% simultaneous after charges, percentage points", 100*gap)
    elif k in (300, 320):
        gap = gap_endpoint(d-u, 4)-.004-1e-10-6.36e-6
        print("Unique tag 95% simultaneous after charges, percentage points", 100*gap)


def reversal(draws, seed):
    """Independent same-energy check. The third endpoint bounds ensemble error to charge code concentration."""
    for k in (250, 1):
        pair = []
        for name in ("original", "new"):
            scores, hits = panel(name, k, 2.20, draws, [seed, k], 0)
            pair.append(report(name, k, 2.20, scores, hits)[:, :, 0])
        old, new = pair
        if k == 250:
            q0 = (1-1/SIZE)**(k-1)
            q1 = q0*(k-1)/(SIZE-1)
            cost = q1*silent_cost(k)+(1-q0-q1)
            first = q0*old[:, 0]-new[:, 1]
        else:
            last = new[:, 0]-old[:, 1]
            loss = new[:, 0]-1
    early, late, neg_loss = gap_endpoint(np.stack((first, last, loss), axis=1), 3)
    print("Common-code ensemble error upper", -neg_loss)
    print("First original minus new, isolated new minus original, 95% simultaneous lower endpoints in percentage points")
    print(100*(early-.003-cost-1e-10-6.36e-6), 100*(late-.0003) if -neg_loss <= .003 else "unresolved")


def scl_reversal(draws, seed):
    paired.fast_scl.install()
    gaps = []
    for k in (250, 1):
        pair = []
        for name in ("original", "new"):
            _, hits = panel(name, k, 2.20, draws, [seed, k], draws, only_scl=True)
            _, count = np.unique(powers(name), return_counts=True)
            pair.append(count @ hits[:, :, 0]/SIZE)
            print(k, name, "SCL128 top hit by level", hits[:, :, 0].mean(1), "overall", describe(pair[-1]), flush=True)
        gaps.append((pair[0]-pair[1]) * (1 if k == 250 else -1))
    early, late = gap_endpoint(np.stack(gaps, axis=1), 2)
    unique = (1-1/SIZE)**249
    print("SCL128 unique early, all-tag early and isolated late 95% simultaneous lower endpoints in percentage points")
    early -= 2*6.36e-6
    print(100*early, 100*(unique*early-(1-unique)), 100*late)


def awgn_upper(s, step=.003, length=M-1, payload=B):
    """Binary-input AWGN meta-converse. Round each softplus deficit down, every CDF up."""
    budget = (length-payload)*np.log(2.)
    t = step*np.arange(int(np.ceil((budget+14.)/step)))
    den = 1 << 31
    cdf = ndtr((2*s+np.log(np.expm1(t+step)))/(2*np.sqrt(s)))
    p = np.diff(np.ceil(den*np.minimum(1., cdf+1e-12)).astype("<u8"), prepend=np.uint64(0))

    def compose(left, right):
        # Coefficients of the product sum to at most den^2 < 2^64. No carry between packed entries.
        a = int.from_bytes(left.tobytes(), "little")
        b = a if left is right else int.from_bytes(right.tobytes(), "little")
        raw = (a*b).to_bytes(16*len(t), "little")
        total = np.frombuffer(raw, dtype="<u8", count=len(t)).cumsum()
        assert total[-1] <= den*den
        return np.diff((total+den-1)//den, prepend=np.uint64(0)).astype("<u8")

    dist = p
    for bit in bin(length)[3:]:
        dist = compose(dist, dist)
        if bit == "1":
            dist = compose(dist, p)
    # For a grid threshold t_j, higher deficit bins contribute zero. Truncation is exact.
    prob = dist.astype(float)/den
    risk = prob.cumsum() + (1-(prob*np.exp(t-budget)).cumsum())*np.exp(budget-t)
    return min(1., risk.min()+1e-12)


def terminal():
    """Tests for unachievable energy at K=250. Ignore all errors outside the weakest class."""
    assert ndtr(.8) <= awgn_upper(.64, length=1, payload=1) < ndtr(.8)+.004
    k = 250
    repeat = 1+SIZE*np.expm1(k*np.log1p(-1/SIZE))/k
    groups = [(["original", "new", "split", "robust", "regret"], .631, .640), (["mass"], .646, .657), (["mass2"], .647, .655)]
    for names, without_cap, with_cap in groups:
        for s, coefficient in [(without_cap, 1.), (with_cap, 320/(2*k))]:
            u = awgn_upper(s)
            for name in names:
                levels, count = np.unique(powers(name), return_counts=True)
                gap = count[0]/SIZE*(1-u)-repeat-.02*coefficient
                db = 10*np.log10(1.28*s/levels[0])
                print("K250 s, upper success, false coefficient, miss floor at dB", s, u, coefficient, gap, name, db, flush=True)
                assert gap > .05


def describe(x):
    if len(x) == 0:
        return "-"
    return np.around(np.stack((x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))))*100, 4).tolist()


def report(name, k, db, scores, hits):
    level, counts = np.unique(powers(name), return_counts=True)
    prop = counts/SIZE
    print("Unique tag, levels, lower/upper x L=1/128 and SCL128 top one and list, means and standard errors in %")
    for e, row, hit in zip(level, scores, hits):
        print(k, db, name, "%.5f"%e, describe(row), describe(hit))
    total = np.einsum("i,ijkl->jkl", prop, scores)
    print(k, db, name, "ALL", describe(total), describe(np.einsum("i,ijk->jk", prop, hits)), flush=True)
    return total


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--scl", type=int, default=768)
    parser.add_argument("--seed", type=int, default=504113)
    parser.add_argument("--unconditional", action="store_true", help="Apply the separate six-cell all-tag comparison")
    parser.add_argument("--reversal", action="store_true", help="First and isolated one-candidate comparison at 2.20 dB")
    parser.add_argument("--terminal", action="store_true", help="Operational impossibility checks with and without a 320-output cap")
    parser.add_argument("--scl-reversal", action="store_true", help="Mask-genie top CRC-valid SCL128 path at 2.20 dB")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    support_check()
    small_check([.021, .093, .322, .451])
    small_check([.21, .22, .23, .24])
    print("CRC-polar bad projection probability per directed pair at most", projection_error(radio.PolarCode(B, M)))
    print("Shared Toeplitz projection mean at most", 319*((1+M/N)**(M-1)-1)/2**(B-18), flush=True)
    if args.scl_reversal:
        scl_reversal(args.draws, args.seed)
    if args.terminal:
        terminal()
    if args.reversal:
        reversal(args.draws, args.seed)
    if args.names:
        assert args.draws > 1 and (args.scl == 0 or 1 < args.scl <= args.draws)
        if args.scl:
            paired.fast_scl.install()
    for k, db in [(250, 2.20), (300, 3.00), (320, 3.50)]:
        for i, name in enumerate(args.names):
            start = perf_counter()
            scores, hits = panel(name, k, db, args.draws, [args.seed, k], args.scl)
            total = report(name, k, db, scores, hits)
            if i == 0:
                ref = total
            else:
                print("First less current, opposite endpoints conditional", describe(ref-total[:, ::-1]))
                if args.names[0] == "original" and name == "new":
                    contrast(k, ref, total, args.unconditional)
            print("Elapsed", round(perf_counter()-start, 2), flush=True)
