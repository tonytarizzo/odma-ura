"""Sharp moment cutoff for the Job 045 sign relaxations and a bound for random public dictionaries."""
from math import comb

import numpy as np

from structure import Derivative, radio
from framework.polar_projected_code import BinaryBasis, integer


def layers(values):
    """Subset XORs in colex order, split by the last selected row."""
    sums = [np.zeros(1, np.uint64)]
    for k in range(1, 8):
        layer = np.empty(comb(len(values), k), dtype=np.uint64)
        for j in range(k-1, len(values)):
            layer[comb(j, k):comb(j+1, k)] = sums[-1][:comb(j, k-1)] ^ values[j]
        sums.append(layer)
    return sums


def tail_minimum(g):
    """Every dependency of size <=15 uses <=7 rows of at least one of two disjoint information sets."""
    h = np.packbits(g[:128, 22:], axis=1).view(np.uint64).ravel()
    perm = np.random.default_rng(25).permutation(127)+1
    found = set()
    for i in (0, 63):
        ix = perm[i:i+63]
        other = np.setdiff1d(perm, ix)
        b = BinaryBasis(h[other])
        assert len(b.rows) == 64
        rows = np.array([b.express(int(h[j])) for j in ix], dtype=np.uint64)
        assert len(BinaryBasis(rows).rows) == 63
        a, c = layers(rows[:31]), layers(rows[31:])
        first, second = BinaryBasis(rows[:31]), BinaryBasis(rows[31:])
        for w in range(1, 8):
            for u in range(w+1):
                x, y = a[u], c[w-u]
                step = max(1, (1<<21)//len(y))
                for base in range(0, len(x), step):
                    z = np.bitwise_count(x[base:base+step, None]^y)
                    if z.min() > 15-w:
                        continue
                    for t, j in zip(*np.nonzero(z <= 15-w)):
                        r, s = int(x[base+t]), int(y[j])
                        f = first.express(r) | (second.express(s)<<31)
                        selected = [int(n) for m, bits in ((ix, f), (other, r^s)) for l, n in enumerate(m) if bits>>l & 1]
                        assert len(selected) == 15 and np.bitwise_xor.reduce(h[selected]) == 0
                        found.add(tuple(sorted(selected)))
    return found


def spectrum(der):
    """MacWilliams transform after integrating the independent slice offsets. Count all checks through order eight."""
    sizes = (der.sign < 0).sum(1)
    width = der.sign.shape[1]
    # All slices with a given shared state have weights w and width-w under their two possible offsets.
    states = np.array([sizes[s] for s in der.state]).T
    hist, multiplicity = np.unique(np.sort(states, axis=1), axis=0, return_counts=True)
    coefficients = np.zeros(129, dtype=np.int64)
    for weights, count in zip(hist, multiplicity):
        distribution = np.array([1])
        for w in weights:
            factor = np.bincount([w, width-w], minlength=width+1)
            distribution = np.convolve(distribution, factor)
        coefficients += count*distribution

    def moment(r):
        total = sum(int(c)*sum((-1)**i * comb(w, i)*comb(128-w, r-i) for i in range(r+1))
                    for w, c in enumerate(coefficients))
        q, rem = divmod(total, int(coefficients.sum()))
        assert rem == 0
        return q
    return [moment(r) for r in range(9)]


def cutoff(g):
    d = list(map(integer, g[:128] ^ g[128:]))
    short = tail_minimum(g)
    lifts = 0
    for s in short:
        b = BinaryBasis(d[j] for j in s)
        parity = integer(np.bitwise_xor.reduce(g[list(s)], axis=0))
        assert parity == 0
        lifts += 1 << (len(s)-len(b.rows))
    rank = len(BinaryBasis(sum(1 << j for j in s) for s in short).rows)
    assert (len(short), rank, lifts) == (483, 44, 51712)
    print("Asymmetric weight 15 supports, rank and lifts", len(short), rank, lifts)

    # A subset of the weight-4 and weight-8 derivative checks suffices to certify the full rank.
    span = BinaryBasis()
    rng = np.random.default_rng(1)
    for size in (2, 3):
        cube = (np.arange(1 << size)[:, None] >> np.arange(size)) & 1
        for _ in range(2048):
            base = int(rng.integers(128)) if size == 2 else 0
            subset = base ^ np.bitwise_xor.reduce(cube*rng.integers(1, 128, size), axis=1)
            if len(set(subset)) == len(subset) and not any(np.bitwise_xor.reduce(g[subset] ^ g[subset+128], axis=0)):
                span.add(sum(1 << int(i) for i in subset))
    assert len(span.rows) == 106
    print("Derivative rank, entropy at order 15", len(span.rows), 255-rank-len(span.rows))
    t, u = spectrum(Derivative()), spectrum(Derivative(True))
    assert t[:8] == u[:8] == [1, 0, 0, 0, 1888, 0, 25088, 0]
    assert t[8] > u[8] and t[8] % 16 == u[8] % 16 == 0
    print("Derivative spectra through 8", t, u)
    print("Missing weight-15 checks, rank 22 and 38", lifts, lifts+(t[8]-u[8])//16)


def random_bank():
    """Union bound over all directed pairs. Both supports are uniform and independent."""
    def hit(r):
        return comb(256, r)/comb(30000, r)
    x = 256/30000
    leading = 59*hit(7)+1829*hit(8)
    lower = leading-comb(1888, 2)*hit(11)
    higher = 25088*hit(11)+sum(comb(128, r)*hit(2*r-1) for r in range(8, 129, 2))
    tail = sum(comb(127, s-7)/comb(s, 7)*(2*x)**s*(1+x)*(1+x*x)**(127-s) for s in range(15, 128))
    upper = leading+higher+tail
    print("One directed pair", lower, upper, "any pair at most", upper*16384*16383)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    code = radio.PolarCode(86, 256, 16, 128)
    cutoff(code.encode(np.eye(86, dtype=np.uint8)).T)
    random_bank()
