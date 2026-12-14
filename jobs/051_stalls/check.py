"""Independent checks on actual polar coefficients, native path order and the per-chip mixture."""
from itertools import product
import unittest

import numpy as np

from receiver import paths, radio, scl
from left import Left, anchored, conventional, extend, field, polar_transform


def spectrum(code, g):
    # An independent Walsh transform of every physical message coefficient in the two-half projection.
    words = code.encode(np.eye(code.payload_bits, dtype=np.uint8))
    mat = words[:, :128] ^ words[:, 128:]
    assert not mat[22:].any() and not words[:, 0].any()
    idx = (1 << np.arange(22))@mat[:22]
    a = np.bincount(idx, weights=g, minlength=1 << 22)
    for j in range(22):
        b = a.reshape(-1, 2, 1 << j)
        first = b[:, 0].copy()
        b[:, 0] += b[:, 1]
        b[:, 1] = first-b[:, 1]
    return a


class Check(unittest.TestCase):
    def test_focused_array(self):
        import pbs
        import power
        jobs = pbs.schedule()
        self.assertEqual(len(jobs), 192)
        self.assertEqual(sum(sum(map(len, g.values())) for _, g, _ in jobs.values()), 10624)
        for k, seeds, grid in pbs.campaign.by_load(jobs):
            self.assertEqual(len(seeds), 64)
            self.assertTrue(all(jobs[s][2] == s for s in seeds))
            self.assertTrue(all(nodes == sorted(set(nodes)) == pbs.GRID[k] for nodes in grid.values()))
            if k == 250:
                self.assertTrue(all(pbs.curves.HIGH[s] == k for s in seeds))
                self.assertTrue(set(pbs.GRID[k]) <= set(pbs.curves.LOWER_GRID))
                self.assertEqual(set(grid), set(pbs.MAIN))
            else:
                self.assertFalse(set(pbs.curves.HIGH) & seeds.keys())
                self.assertEqual(set(grid), set(pbs.MAIN | pbs.REVIEW))
        np.testing.assert_array_equal(power.powers("original"), np.repeat(radio.LEVELS[radio.GROUP], 2))
        np.testing.assert_array_equal(power.powers("new"), np.repeat(power.waveforms.powers("bridge"), 2))

    def test_top(self):
        rng = np.random.default_rng(51018)
        for payload in (85, 86):
            code = radio.PolarCode(payload, 256, 16, 128)
            law = Left(code)
            for g in (rng.normal(size=128), np.zeros(128)):
                bits, scores = law.top(g, 512)
                self.assertEqual(len(np.unique(bits, axis=0)), 512)
                self.assertFalse(polar_transform(bits)[:, code.frozen[:128]].any())
                np.testing.assert_allclose((1.-2.*bits)@g, scores, rtol=1.e-12, atol=1.e-12)
                a = spectrum(code, g)
                z = np.log(np.exp(a-a.max()).sum())+a.max()
                self.assertAlmostEqual(law.tree.infer(g)[1], z, places=11)
                truth = np.sort(np.partition(a, -512)[-512:])[::-1]
                np.testing.assert_allclose(scores, truth, atol=1.e-11)

    def test_suffix(self):
        rng = np.random.default_rng(51131)
        for kind in (radio.PolarCode, scl.RepetitionPolarCode):
            for limit in (8, 128, 512):
                code = kind(85, 256, 16, limit)
                data = rng.integers(2, size=85, dtype=np.uint8)
                for llr in (rng.normal(size=256), 3.*(1-2.*code.encode(data))+rng.normal(size=256)):
                    bits, metric = conventional(code, field(llr, False))
                    a, c = extend(code, llr, bits, metric)
                    ref, actual, _ = paths(code, llr)
                    np.testing.assert_array_equal(a, ref)
                    np.testing.assert_allclose(c, actual, atol=1.e-10, rtol=1.e-10)
                result, _ = anchored(code, llr)
                np.testing.assert_array_equal(result[0], data)

    def test_interleaver(self):
        from layout import pair_order, rank_order
        code = radio.PolarCode(85, 256, 16, 128)
        x = code.encode(np.eye(85, dtype=np.uint8))
        def ranks(matrix):
            rows = matrix.T.copy()
            values = [0]
            for i, row in enumerate(rows):
                indices = np.flatnonzero(row)
                if len(indices):
                    rows[i+1:] ^= rows[i+1:, indices[0], None]*row
                values.append(values[-1]+int(bool(len(indices))))
            return np.array(values)
        h = np.arange(256)
        adjacent = pair_order(h, True)
        for arm in ("adjacent", "paired", "individual"):
            perm = adjacent if arm == "adjacent" else rank_order(code, arm)
            assert perm[0] == 255
            np.testing.assert_array_equal(np.sort(perm), h)
            payload = ranks(x[:, np.argsort(perm)[:-1]])
            if arm == "individual":
                np.testing.assert_array_equal(payload, np.minimum(85, h))
                continue
            mate = perm[:128].copy()
            mate[0] = -1
            first = np.maximum(mate, perm[128:])
            np.testing.assert_array_equal(np.sort(first), np.arange(0, 255, 2))
            products = ranks((x[:, :128]^x[:, 128:])[:, np.argsort(first)])[(h+1)//2]
            if arm == "paired":
                np.testing.assert_array_equal(products, np.minimum(22, (h+1)//2))
                np.testing.assert_array_equal(payload, np.minimum(np.minimum(85, h), 22+h//2))
            print(arm, "pair and payload ranks", products[[43, 85, 126]], payload[[43, 85, 126]])

    def test_mixture(self):
        rng = np.random.default_rng(51239)
        from convolution import kernel
        for num in (1, 4, 8):
            n = 4
            sites = np.arange(n, dtype=np.int32)
            ptr = np.arange(n+1, dtype=np.int32)*num
            edges = np.arange(num*n, dtype=np.int32).reshape(num, n).T.flatten()
            group, levels = np.arange(num, dtype=np.int32)%3, np.array([.67, .97, 1.17])
            q = rng.random((num, n))
            sign = rng.uniform(-1., 1., (num, n))
            sign[:, 0] = 1.
            q[0, 1] = 1.
            u, v = rng.normal(size=n), .3+rng.random(n)
            cleared = np.zeros(num, dtype=bool)
            out = np.empty((3, n))
            for p in range(num):
                self.assertEqual(kernel()(n, p, sites, ptr, edges, group, levels, q, sign, cleared, u, v, out), 0)
                ref = np.zeros_like(out)
                other = np.arange(p+1, num)
                for state in product([-1, 0, 1], repeat=len(other)):
                    mass = np.ones(n)
                    for j, t in zip(other, state):
                        mass *= q[j]*(1+sign[j]*t)/2 if t else 1-q[j]
                    delta = u-sum(t*levels[group[j]] for j, t in zip(other, state))
                    ref += mass*np.exp(-.5*(delta+np.array([-1., 0., 1.])[:, None]*levels[group[p]])**2/v)
                np.testing.assert_allclose(out, np.log(ref), atol=1.e-12)
                cleared[p] = True


if __name__ == "__main__":
    unittest.main()
