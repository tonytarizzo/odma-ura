"""Algebraic identifiability on the 046 masks, with new amplitudes and one punctured sign.

Only a sufficient condition. Nearest-lattice decoding needs extremely high SNR.
"""
from collections import Counter
from math import comb
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"046_unknown_load"))
from design import GROUP, N, P, PEAK, PCLASS, geometry, solution
from radio import MAX_K, PolarCode, integer
from baselines.polar import polar_transform

D, POLY = 86, (1 << 86) + (1 << 21) + 1
CODE = PolarCode(D, 256, 16)
FULL = CODE.encode(np.eye(D, dtype=np.uint8)).T
G = FULL[1:-1]
# A punctured subcode of RM(4,7). Repeating B protects differences on at least 14 chips.
ROWS = sorted(range(128), key=int.bit_count, reverse=True)[:D]
B = polar_transform(np.eye(128, dtype=np.uint8)[ROWS]).T[:-1]
Q, R = np.array([27, 26, 20]), np.array([2, 4, 8])
ENERGY = 1 + 4*(255*Q**2 + 254*R**2)
MEAN = ENERGY[GROUP].mean()
STEP = 1/np.sqrt(MEAN)


def mul(x, y):
    a = 0
    while y:
        if y & 1:
            a ^= x
        y >>= 1
        x <<= 1
        if x >> D:
            x ^= POLY
    return a


def field_check():
    # Rabin irreducibility test. The prime factors of 86 are 2 and 43.
    x = 2
    for i in range(1, D+1):
        x = mul(x, x)
        if i in (2, 43):
            a, b = POLY, x ^ 2
            while b:
                while a.bit_length() >= b.bit_length():
                    a ^= b << (a.bit_length()-b.bit_length())
                a, b = b, a
            assert a == 1
    assert x == 2


def bits(x):
    return np.unpackbits(np.frombuffer(x.to_bytes(11, "big"), np.uint8))[-D:]


def solve(A, rhs, rank=D):
    """Binary elimination. Return one solution only at the required rank."""
    pivots = {}
    for row, bit in zip(np.packbits(A, axis=1), rhs, strict=True):
        v = (int.from_bytes(row, "big") >> 1) | int(bit)
        while v > 1:
            k = v.bit_length()-1
            if k not in pivots:
                pivots[k] = v
                break
            v ^= pivots[k]
        if v == 1:
            return None
    if len(pivots) == rank:
        x = 1
        for k, v in sorted(pivots.items()):
            x |= ((v & x).bit_count() & 1) << k
        return x >> 1


def stability():
    """Separate continuous perturbation of the 046 waveform, without the lattice or markers."""
    for i, dimension in enumerate((27, 28)):
        other = FULL[1-i::2]
        assert solve(other, np.zeros(128), D-dimension) == 0
    upper = 2/np.sqrt((1-2.**-27)*(1-2.**-28))
    # For e(t)=(1-t)e+t, use t*h as the balanced amplitude perturbation.
    e = solution()[1]
    h = (PEAK-1)/(32*np.sqrt(PEAK))
    low = np.minimum(e, 1)
    assert 256*h*h < low.min()/10
    # The smallest amplitude as a function of t is concave. Check both endpoints.
    assert min(np.sqrt(e.min()/256), np.sqrt(1/256-h*h)-h) > h*np.sqrt(14)
    cost = (e-1)**2/(np.sqrt(e)+np.sqrt(low))**2 + 508*np.sqrt(e/low)*h*h/(1+np.sqrt(1-256*h*h/low))
    print("Old even/odd supported dimensions: 27, 28. Lower and upper coefficients per RMS budget:",
          2*h*np.sqrt(14/(PCLASS @ cost)), upper)


def continuous_book(t, pos=None):
    """Original 255 data positions and class pilots, with a balanced amplitude perturbation."""
    if not 0 < t <= 1:
        raise ValueError("Require 0 < t ≤ 1")
    e = (1-t)*solution()[1]+t
    eps = t*(PEAK-1)/(32*np.sqrt(PEAK))
    a = np.sqrt(e/256)
    c = np.sqrt(a*a-eps**2)
    assert np.allclose(2*a*a+254*(c*c+eps**2), e, rtol=0, atol=1e-14)
    assert abs(PCLASS @ e-1) < 1e-14 and e.max() <= PEAK+1e-14
    assert 256*(c.max()+eps)**2 <= PEAK+1e-14 and c.min() > 5*eps
    if pos is None:
        pos = geometry(4601000, "regions").positions[:, 1:]
    return pos, a, c, eps


def continuous_signal(book, words):
    pos, a, c, eps = book
    y = np.zeros(N)
    for w in words:
        p, x = divmod(w, 1 << D)
        i = GROUP[p]
        signs = 1.-2.*CODE.encode(bits(x))
        h = 1.-2.*((B @ bits(mul(x, mul(x, x)))) & 1)
        y[i] += a[i]
        y[pos[p, :-1]] += signs[1:-1]*(c[i]+eps*np.r_[h, -h])
        y[pos[p, -1]] += signs[-1]*a[i]
    return y


def continuous_run(scenario):
    """Unknown load 0–2 only. Under sup-norm noise < eps the recovered multiset is exact."""
    book, y = scenario
    pos, a, c, eps = book
    counts = np.rint(y[:3]/a).astype(int)
    k = int(counts.sum())
    fail = Counter(), dict(certified=False, estimate=None)
    if (counts < 0).any() or k > 2:
        return fail
    out = Counter()
    if k:
        flags = np.abs(y) > (c.min()-eps)/2
        scores = flags[pos].sum(1)
        chosen = np.flatnonzero(scores > 30)
        if len(chosen) > k:
            return fail
        if k == 2 and len(chosen) < 2:
            p = int(scores.argmax())
            i = GROUP[p]
            u, v = np.indices((3, 3)).reshape(2, 9)
            levels = 2*(c[i]*(1-u)+eps*(1-v))
            choice = np.abs(y[pos[p, :-1], None]-levels).argmin(1)
            xs = pair(i, np.arange(254), (Q[i]*u+R[i]*v)[choice])
            if xs is None:
                return fail
            out.update((p << D) | x for x in xs)
        else:
            degree = np.bincount(pos[chosen].ravel(), minlength=N)
            for p in chosen:
                keep = degree[pos[p]] == 1
                x = solve(FULL[1:][keep], y[pos[p, keep]] < 0)
                if x is None:
                    return fail
                out[(int(p) << D) | x] += 1
    if out.total() != k or np.max(np.abs(y-continuous_signal(book, out.elements()))) >= eps:
        return fail
    return out, dict(certified=True, estimate=k)


def mask_check(pos):
    """Original 255 data chips. At overlap ≤14, RM distance 16 already suffices."""
    A = csr_matrix((np.ones(pos.size, np.int16), pos.ravel(), np.arange(P+1)*255), shape=(P, N))
    transpose = A.T.tocsr()
    exceptional = 0
    for start in range(0, P, 64):
        overlap = (A[start:start+64] @ transpose).toarray()
        np.fill_diagonal(overlap[:, start:], 0)
        assert overlap.max() <= 15
        for j, q in zip(*np.nonzero(overlap == 15)):
            p = start+j
            private = FULL[1:][~np.isin(pos[p], pos[q])]
            assert solve(private, np.zeros(len(private))) == 0 and solve(private, np.ones(len(private))) is None
            exceptional += 1
    assert exceptional == 14
    print("Original bank directed overlaps: maximum 15, 14 exceptions passed both private tests.")
    return int(p), int(q)


def bank(check=False):
    pos = geometry(4601000, "regions").positions[:, 1:]
    if check:
        p, q = mask_check(pos)
        x, z = (p << D) | 123, (q << D) | 456
        for t in (.25, 1.):
            book = continuous_book(t, pos)
            noise = np.random.default_rng(470011).choice([-.99, .99], N)*book[-1]
            for words in ([], [x], [x, z], [x, x], [x, x ^ 456], [123, 5462 << D]):
                obs = continuous_signal(book, words)+noise
                out, meta = continuous_run((book, obs))
                assert meta["certified"] and out == Counter(words)
        print("Continuous 0–2 user checks passed at t=.25 and 1, including 15-chip overlap:", p, q)
    data = pos[:, :-1].copy()
    marker = np.arange(3, P+3)
    spare = P+3
    for p in np.flatnonzero((data == marker[:, None]).any(1)):
        while spare in data[p]:
            spare += 1
        marker[p] = spare
        spare += 1
    assert marker.max() < N and len(set(marker)) == P and not (data == marker[:, None]).any()
    return data, marker


def term(i, x):
    c = CODE.encode(bits(x))[1:-1]
    h = (B @ bits(mul(x, mul(x, x)))) & 1
    return Q[i]*c + R[i]*(c ^ np.r_[h, 1-h])


def transmit(book, words):
    data, marker = book
    y = np.zeros(N, dtype=int)
    for word in words:
        p, x = divmod(word, 1 << D)
        i = GROUP[p]
        y[i] += 2*Q[i]
        y[marker[p]] += 1
        y[data[p]] += 2*(Q[i]+R[i])-4*term(i, x)
    return STEP*y


def pair(i, rows, values):
    table = {Q[i]*a+R[i]*b: (a, b) for a in range(3) for b in range(3)}
    assert len(table) == 9
    if not len(rows) or any(v not in table for v in values):
        return
    a, b = np.array([table[v] for v in values]).T
    d = solve(G[rows], a & 1)
    e = solve(B[rows % 127], (a ^ b) & 1)
    if d is None or e is None:
        return
    if d == 0:
        x = solve(G[rows], a//2)
    else:
        # x³+(x+d)³+d³ = d x(x+d), a binary linear map with kernel {0,d}.
        basis = (1 << j for j in reversed(range(D)))
        derivative = np.array([bits(mul(d, mul(x, x ^ d))) for x in basis]).T
        x = solve(derivative, bits(e ^ mul(d, mul(d, d))), D-1)
    if x is not None:
        return x, x ^ d


def run(scenario):
    """A certificate concerns the rounded sum. Exact recovery needs all observation errors < STEP/2."""
    (data, marker), obs = scenario
    y = np.rint(obs/STEP).astype(int)
    totals = y[:3]//(2*Q)
    fail = Counter(), dict(certified=False, estimate=None)
    if (totals < 0).any() or totals.sum() > MAX_K or (y[:3] != 2*Q*totals).any():
        return fail
    y[:3] = 0

    def baseline(counts):
        active = np.repeat(np.arange(P), counts)
        weight = 2*(Q+R)[GROUP[active]]
        return np.bincount(data[active].ravel(), np.repeat(weight, 254), minlength=N).astype(int)

    odd = y[marker] % 2
    if odd.sum() > totals.sum():
        return fail
    m = (y[marker]-baseline(odd)[marker]) % 4
    if m.max() > 2 or not np.array_equal(np.bincount(GROUP, m), totals):
        return fail
    y[marker] -= m
    r = baseline(m)-y
    if (r % 4).any():
        return fail
    r //= 4
    out = Counter()
    doubles = np.flatnonzero(m == 2)
    blocked = np.bincount(data[doubles].ravel(), minlength=N)
    for stage in range(4):
        todo = doubles if stage == 3 else np.flatnonzero((GROUP == stage) & (m == 1))
        degree = blocked.copy()
        if stage < 3:
            np.add.at(degree, data[todo], 1)
        while len(todo):
            stuck = []
            for p in todo:
                i = GROUP[p]
                rows = np.flatnonzero(degree[data[p]] == 1)
                values = r[data[p, rows]]
                if stage == 3:
                    xs = pair(i, rows, values)
                else:
                    x = solve(G[rows], (values >> stage) & 1)
                    xs = None if x is None else (x,)
                if xs is None:
                    stuck.append(p)
                    continue
                for x in xs:
                    out[(int(p) << D) | x] += 1
                    r[data[p]] -= term(i, x)
                if stage < 3:
                    degree[data[p]] -= 1
            # Demand both ranks for every doubled mask before any double is peeled.
            if len(stuck) == len(todo) or (stage == 3 and stuck):
                return fail
            todo = stuck
    return fail if r.any() else (out, dict(certified=True, estimate=out.total()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions")
    field_check()
    stability()
    assert min(j.bit_count() for j in ROWS) == 3 and min(int(j).bit_count() for j in CODE.information) == 4
    assert G.shape == (254, D) and not CODE.encode(np.eye(D, dtype=np.uint8))[:, 0].any()
    assert np.all(Q % R == R//2) and (Q > 2*R).all()
    assert ENERGY.max()/MEAN < PEAK and 256*4*(Q+R).max()**2/MEAN < PEAK
    print("Packet energies, 256×peak chip energy, step:", ENERGY/MEAN, 256*4*(Q+R).max()**2/MEAN, STEP)
    print("Within-mask pair distance lower bounds:", 4*STEP*np.minimum((Q-2*R)*np.sqrt(15), R*np.sqrt(14)))
    start = perf_counter()
    book = bank(check=True)
    print("Setup plus separate continuous-design overlap audit seconds:", perf_counter()-start)
    a, b = [sum(1 << (D-1-j) for j in ids) for ids in [(8, 34), (71, 82)]]
    enc = lambda v: CODE.encode(bits(v))
    assert np.array_equal(enc(a)+enc(b), enc(0)+enc(a ^ b))
    for p in [0, 5462, 10923]:
        w = int(p) << D
        for xs in [(a, b), (0, a ^ b), (a, a)]:
            words = [w+x for x in xs]
            assert run((book, transmit(book, words)))[0] == Counter(words)
    assert not run((book, transmit(book, [a]*4)))[1]["certified"]
    db = 56.
    sd = 1/np.sqrt(200*10**(db/10))
    print("Bound on any rounding error:", 2*N*ndtr(-STEP/(2*sd)), "at dB:", db)
    for seed, k in enumerate((0, 1, 200, 249, 250, 251, 320), 4700101):
        rng = np.random.default_rng([46101, seed])
        words = [integer(x) for x in rng.integers(2, size=(k, 100), dtype=np.uint8)]
        obs = transmit(book, words) + np.random.default_rng([46102, seed]).normal(0, sd, N)
        start = perf_counter()
        out, meta = run((book, obs))
        elapsed = perf_counter()-start
        pairs = sum(v == 2 for v in Counter(w >> D for w in words).values())
        print(seed, k, "pairs:", pairs, "certified:", meta["certified"], "seconds:", round(elapsed, 3))
        assert meta["certified"] and out == Counter(words)
    print("IID probability upper bound on any triple at K250:", comb(250, 3)/P**2)
