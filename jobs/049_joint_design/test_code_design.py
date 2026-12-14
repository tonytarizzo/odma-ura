"""Sharp tree-size certificate for the derivative prior. Run directly for exhaustive checks and timings."""
from time import perf_counter, process_time
import unittest

import numpy as np

from code_design import Tree, partition, radio
from structure import Derivative

CASES = {(12, 16): (23, 11, 6400), (14, 16): (22, 10, 3840), (15, 16): (22, 10, 3840),
         (16, 16): (21, 12, 11520), (12, 12): (21, 12, 11520),
         (14, 12): (20, 12, 11520), (12, 8): (19, 11, 6144), (14, 8): (18, 10, 4096)}


def shortened(masks):
    """Maximum dimension supported on t coordinates via the Boolean upper-shadow bound."""
    full = sum(1 << x for x in masks)
    above = {m: sum(1 << j for j in range(128) if j & m == m) for m in masks}
    profile = [0]*129

    def visit(rem, shadow):
        if not rem:
            i = shadow.bit_count()
            profile[i] = max(profile[i], (shadow & full).bit_count())
            return
        bit = rem & -rem
        add = above[bit.bit_length()-1]
        visit(rem ^ bit, shadow)
        visit(rem & ~add, shadow | add)

    visit(full, 0)
    return list(map(int, np.maximum.accumulate(profile)))


def certificate(code):
    masks = {127-int(i) for i in code.information if i < 128}
    assert all(m ^ bit in masks for m in masks for bit in (1, 2, 4, 8, 16, 32, 64) if m & bit)
    k, u = len(masks), shortened(masks)
    # Root at one distinguished leaf. Minimize peak log2 support and total positive entries separately.
    peak, total = [0, 0], [0, 0]
    for t in range(2, 128):
        branches = [(i, k-u[i]-u[t-i]-u[128-t]) for i in range(1, t//2+1)]
        peak.append(min(max(peak[i], peak[t-i], b) for i, b in branches))
        total.append(min(total[i]+total[t-i]+(1 << b) for i, b in branches))

    # Join the two halves centrally. Depth j fixes bits 0,...,j-1, starting with the least significant.
    r = [len({m >> j for m in masks}) for j in range(8)]
    a = [sum(m % (1 << j) == (1 << j)-1 for m in masks) for j in range(8)]
    widths = [r[j]-2*a[j+1] for j in range(1, 7)]
    assert peak[-1] == max(widths)
    assert total[-1] == sum(1 << (j+b) for j, b in enumerate(widths, 1))
    return (k, peak[-1], total[-1]), widths, u


def generator(code):
    g = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
    d = g[:, :128] ^ g[:, 128:]
    left = code.information[code.information < 128]
    rows = (np.arange(128) & (127-left[:, None])) == 0
    np.testing.assert_array_equal(d[:len(left)], rows)
    assert not d[len(left):].any() and not g[:, 0].any() and len(np.unique(g.T, axis=0)) == 256
    return d[:len(left)]


def direct(d, g):
    """All 2^rank codewords, using only the physical encoder matrix. Moderate fields for this check."""
    def vectors(n):
        return np.unpackbits(np.arange(1 << n, dtype='>u2').view(np.uint8).reshape(-1, 2), axis=1)[:, -n:]
    block = (vectors(13) @ d[:13]) & 1
    total, mean = 0., np.zeros(128)
    for suffix in vectors(len(d)-13):
        signs = 1.-2.*(block ^ ((suffix @ d[13:]) & 1))
        w = np.exp(signs @ g)
        total += w.sum()
        mean += w @ signs
    return mean/total, np.log(total)


class SignTree(unittest.TestCase):
    def test_certificates(self):
        for (p, c), expected in CASES.items():
            self.assertEqual(certificate(radio.PolarCode(100-p, 256, c))[0], expected)

    def test_split_information(self):
        from code_design import split_order, polar, patch
        for left in (16, 18, 20, 22, 24):
            order = split_order(left, 102)
            np.testing.assert_array_equal(np.sort(order), np.arange(256))
            with patch.object(polar, "_RELIABILITY", order):
                c = polar.PolarCode(86, 256)
                self.assertEqual(len(generator(c)), left)
                self.assertEqual(Tree(c).rank, left)
                for constructor in (polar.PolarCode, radio.transfer.RepetitionPolarCode):
                    for size in (128, 512, 4096):
                        other = constructor(86, 256, 16, size)
                        np.testing.assert_array_equal(c.information, other.information)
            if left == 22:
                np.testing.assert_array_equal(c.information, polar.PolarCode(86, 256).information)

    def test_tree(self):
        rng = np.random.default_rng(49001)
        for p in (12, 13, 14, 15):
            for c in (8, 12, 16):
                code = radio.PolarCode(100-p, 256, c)
                t = Tree(code)
                self.assertEqual(len(generator(code)), t.rank)
                g = rng.normal(size=128)
                np.testing.assert_allclose(t.infer(g)[0], t.log_infer(
                    (g.reshape(32, 2, 2).T @ t.sign.T).reshape(t.shape))[0], atol=1e-12)
                for llr in (rng.normal(size=256)*4, np.full(256, 50.), np.full(256, -50.)):
                    a, b, z = t.message(llr, evidence=True)
                    self.assertTrue(np.isfinite(z) and np.isfinite(a).all() and np.isfinite(b).all())
                    if t.rank == 22:
                        u, v, w = Derivative().message(llr, evidence=True)
                        np.testing.assert_allclose(np.r_[a, b, z], np.r_[u, v, w], atol=1e-10, rtol=1e-10)
                    for j in (0, 9, 128, 251):
                        removed = llr.copy()
                        removed[j] = 0.
                        mean, _, logz = t.message(removed, evidence=True)
                        np.testing.assert_allclose([mean[j], logz], [a[j], b[j]], atol=1e-10, rtol=1e-10)


def benchmark():
    observations = np.random.default_rng(49000).normal(size=(128, 256))*3.
    models = [Derivative(), Tree(radio.PolarCode(86, 256, 16))]
    times = np.empty((5, 2, 2))
    for j in range(5):
        for i in (j % 2, 1-j % 2):
            wall, cpu = perf_counter(), process_time()
            for llr in observations:
                models[i].message(llr, evidence=True)
            times[j, i] = [perf_counter()-wall, process_time()-cpu]
    print("Median microseconds/query (wall and CPU). Rows for 048 and matched tree", 1e6*np.median(times, axis=0)/128)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    rng = np.random.default_rng(49000)
    for (p, c), expected in CASES.items():
        code = radio.PolarCode(100-p, 256, c)
        bounds, levels, profile = certificate(code)
        assert expected == bounds
        print(p, c, "rank, peak log2, total, levels", bounds, levels, "parts", list(map(len, partition(code))))
        print("Generalized weights", (1+np.flatnonzero(np.diff(profile))).tolist())
        g = rng.normal(size=128)*.7
        post, z = Tree(code).infer(g)
        mean, logsum = direct(generator(code), g)
        err = max(np.abs(mean-np.tanh(post)).max(), abs(z-logsum))
        print("Exhaustive check error", err, flush=True)
        assert err < 1e-11
    benchmark()
