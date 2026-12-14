"""Independent combinatorial and physical checks. Run with uv run python jobs/050_robust_power/test_power.py."""
from itertools import combinations, combinations_with_replacement, product
import unittest

import numpy as np

import contact
import envelope
import finite
import power


def last_crossing(k, w, q):
    # A distinct route from finite.law. Subtract every possible later *last* contact,
    # conditional on the present one. The unmarked reports are exchangeable.
    def distribution(n, prob):
        mass = np.array([[1.]])
        for _ in range(n):
            next_mass = np.zeros((len(mass)+1, mass.shape[1]+max(w)))
            next_mass[:-1, :mass.shape[1]] += (1.-sum(prob))*mass
            for jump, chance in zip(w, prob):
                next_mass[1:, jump:jump+mass.shape[1]] += chance*mass
            mass = next_mass
        return mass

    survive = {}
    answer = np.zeros(k+1)
    for t in reversed(range(len(q))):
        boundary = distribution(k, q[t])[:, t]
        for n in np.flatnonzero(boundary):
            chance = 1.
            if n < k:
                for r in range(t+1, min(t+(k-n)*max(w)+1, len(q))):
                    jump = distribution(k-n, (q[r]-q[t])/(1.-q[t].sum()))[:, r-t]
                    chance -= sum(p*survive.get((r, n+i), 0.) for i, p in enumerate(jump))
            survive[t, n] = chance
            answer[n] += chance*boundary[n]
    return answer


class PowerChecks(unittest.TestCase):
    def test_law(self):
        rng = np.random.default_rng(417)
        for k, weights in [(5, [1, 3, 4]), (8, [2, 3, 5]), (7, [4, 6, 9])]:
            w = np.array(weights)
            marks = rng.exponential(size=(k*max(w)+2, 3))
            marks[2::3] = 0.
            q = marks.cumsum(0)[:-1]/marks.sum()
            direct = last_crossing(k, w, q)
            self.assertAlmostEqual(direct.sum(), 1.)
            np.testing.assert_allclose(finite.law(k, w, q), direct, atol=1.e-12)
            limited = finite.law(k, w, q, band=1., jumps=1)
            self.assertTrue(np.all(limited <= direct+1.e-12))

    def test_relief(self):
        a = np.array([.05, .10, .41, .44])
        for r in ([.05, .02, 0.], [.09, -.03, .01], [-.01, 0., .02]):
            cost, v = contact.chain(a, r)
            w = 1.+v[:, None]*np.array([-.5, -.5, -.5, -.5, 2.])
            d = contact.excess(w, a)
            self.assertTrue(np.all(d[:-1] <= -np.array(r)+1.e-14))
            self.assertAlmostEqual(d[-1], cost)
        # Direct expectation over all ordered tag/rival pairs, including the same prefix.
        at = np.array([[0, 1], [0, 3], [2, 3], [1, 3], [0, 3], [0, 2]])
        counts = [1, 3, 2]
        w = contact.densities(at, 4, counts)
        e = np.array([1.3, 1.1, .7])
        a = counts*e/6
        classes = np.repeat(np.arange(3), counts)[::-1]
        for i in range(3):
            total = sum(e[l]*len(set(u) & set(v)) for u, j in zip(at, classes) for v, l in zip(at, classes) if l >= i == j)
            self.assertAlmostEqual(total/(6*counts[i]), sum(a[i:])+contact.excess(w, a)[i])

    def test_integer_optimum(self):
        # Exhaust every n=4 bank (up to within-class permutations) with 1,2,1,2 packets and m=2.
        n, m = 4, 2
        counts = np.array([1, 2, 1, 2])
        p = counts/counts.sum()
        e = np.array([1.7, 1.2, .82, .54])
        a = p*e
        c = p*np.array([1., 1.02, 2.9, 4.])
        ideal = envelope.gram(envelope.balanced(counts, n, m))
        predicted = c@np.triu(ideal)@a
        chips = [np.bincount(s, minlength=n) for s in combinations(range(n), m)]
        def choices(k):
            return [np.sum(rows, axis=0)*n/(k*m) for rows in combinations_with_replacement(chips, k)]
        banks = np.asarray(list(product(*(choices(k) for k in counts))))
        cost = np.einsum("biq,bjq,ij->b", banks, banks, np.triu(np.outer(c, a)))/n
        self.assertAlmostEqual(cost.min(), predicted)
        self.assertGreater(cost.max(), cost.min())

    def test_published_peak(self):
        for k, db, row in [(250, 2.70, [.64, .92, 1.44]), (300, 3.70, [.50, .92, 1.58])]:
            threshold = envelope.onset(row).min()
            noise = 150/((k-1)*10**(db/10))
            self.assertLess(noise, threshold)
            for l in [noise, threshold, threshold+.001]:
                ratios = row/(l+np.cumsum(row)/3.)
                self.assertEqual(ratios.min() >= ratios[-1]-1.e-12, l <= threshold)

    def test_equal_stages(self):
        from scipy.optimize import linprog
        noise = envelope.design()[2]
        for cap in (1.38, 1.44, 1.58, 1.70):
            f, e, anchors, _ = envelope.equal_stages(noise, cap)
            # Compute pointwise optima independently by bisection of linear feasibility.
            grid = np.unique(np.r_[np.linspace(*noise, 1001), anchors])
            target = np.minimum(3.*(1.-(grid/(1.+grid))**(1./3.)), cap/(1.+grid))
            eye, tail = np.eye(3), np.triu(np.ones((3, 3)))/3
            for l in np.r_[anchors, grid[::250]]:
                low, high = 0., 3.
                for _ in range(30):
                    t = (low+high)/2
                    check = linprog(np.zeros(3), t*tail-eye, -np.full(3, l*t), np.ones((1, 3)), [3.],
                                    bounds=(0., cap), options={"primal_feasibility_tolerance": 1.e-9})
                    if check.success:
                        low = t
                    else:
                        high = t
                self.assertAlmostEqual(low, target[np.searchsorted(grid, l)], places=7)
            # A single linear program on an overdetermined set of constraints, using scaled packet energies.
            A = target[:, None, None]*tail-eye
            b = -np.repeat(grid*target, 3)
            solution = linprog(np.ones(3)/3, np.vstack([A.reshape(-1, 3), eye-cap/3]), np.r_[b, np.zeros(3)])
            self.assertTrue(solution.success)
            self.assertAlmostEqual(f, solution.fun, places=8)
            self.assertAlmostEqual(e.mean(), 1.)
            self.assertLessEqual(e.max(), cap+1.e-12)
            self.assertLessEqual((A.reshape(-1, 3)@(e*f)-b).max(), 1.e-12)
            if f > 1.+1.e-8:  # When the cap binds everywhere the later stages have slack.
                np.testing.assert_allclose(e, solution.x/f, atol=1.e-8)

    def test_real(self):
        p, ref, noise = envelope.design()
        counts = np.rint(power.SIZE*p).astype(int)
        model = power.geometry(5000086, "integer")
        power.waveforms.check(model)
        w = contact.densities(model.positions, model.n, counts)
        degree = envelope.balanced(counts)
        np.testing.assert_allclose(w, degree/degree.mean(axis=1, keepdims=True), atol=1.e-14)
        B = w@w.T/model.n
        gamma, e, active, c = envelope.solve(p, ref, noise, B)
        np.testing.assert_allclose(model.pattern_energy, np.repeat(e, counts)[::-1], atol=1.e-14)
        self.assertAlmostEqual(gamma, .981923691521)
        grid = np.linspace(*noise, 2001)[:, None]
        ref_q = np.maximum(*(v/(grid+np.triu(np.ones_like(B))@(p*v)) for v in ref))
        ratio = (e/(grid+np.triu(B)@(p*e)))/ref_q
        np.testing.assert_allclose(ratio.min(0), gamma, atol=1.e-12)
        self.assertTrue(np.all(np.diff(c/p) > 0))
        self.assertAlmostEqual(c@noise[active], 1.)
        for parts in (1, 4):
            energy = power.powers("new")
            counts, mass, r, cost, _ = contact.stages(energy, parts, 1200, 1/(parts+1))
            at = contact.bank(5000086, energy, parts)
            d = contact.excess(contact.densities(at, 30000, counts), mass)
            self.assertTrue(np.all(d[:-1] <= -r))
            self.assertTrue(cost <= d[-1] <= cost+.0005)

    def test_price(self):
        from chip_bank import bank
        p, ref, noise = envelope.design()
        l = noise[0]
        f, e, _ = envelope.energy_penalty(p, ref, l)
        self.assertAlmostEqual(10*np.log10(f), .20205388833)
        ratio, fixed, active, c = envelope.unaware(p, ref, noise)
        self.assertAlmostEqual(10*np.log10(ratio), .03287238305)
        self.assertTrue(np.all(np.diff(c/p) > 0))
        grid = np.linspace(*noise, 1001)
        q = np.maximum(*(v/(grid[:, None]+envelope.suffix(v*p)) for v in ref))
        adapted = np.stack([envelope.adaptive(p, ref, t)[1] for t in grid])
        oracle = grid/(adapted/q-envelope.suffix(p*adapted)).min(1)
        np.testing.assert_allclose(oracle, grid*(1./(1.-p*q).prod(1)-1.), atol=1.e-13, rtol=0.)
        loss = grid/(fixed/q-envelope.suffix(p*fixed)).min(1)/oracle
        self.assertAlmostEqual(loss.max(), ratio)
        self.assertAlmostEqual(loss[0], loss[-1])
        for profile in ("regret", "unaware"):
            energy = power.powers(profile)
            sites, amp = bank(5000194, energy)
            self.assertTrue(np.all(np.diff(sites, axis=1) > 0))
            self.assertLess(np.max(amp)**2*256, power.PEAK)
            np.testing.assert_allclose((amp**2).sum(1), energy, rtol=0., atol=1.e-13)
            for v in np.unique(energy):
                idx = v == energy
                density = np.bincount(sites[idx].ravel(), amp[idx].ravel()**2)*30000/(v*idx.sum())
                np.testing.assert_allclose(density, 1., atol=1.e-13, rtol=0.)

    def test_variable_fractions(self):
        p, ref, noise = envelope.design()
        t = np.max(ref/(noise[0]+envelope.suffix(p*ref)), axis=0)
        f, q, e, b = envelope.free(p, ref, noise[0])
        self.assertAlmostEqual(10*np.log10(f), .192276032061)
        np.testing.assert_allclose(e/(noise[0]/f+envelope.suffix(q*e)), t)
        # Directly verify the global dual identity at unrelated population fractions.
        rng = np.random.default_rng(50101)
        x = rng.dirichlet(np.ones(3), size=5000)
        x = x[(x*t < 1.).all(1)]
        u, opt, delta = 1.-b*x, 1.-b*q, x-q
        bound = (x*(b*noise[0]+(1.-b/t)*ref.max(0))/u.cumprod(1)).sum(1)
        rhs = -b[1]*delta[:, 0]*delta[:, 1]*u[:, 2]+b[2]*delta[:, 2]**2*opt[1]
        np.testing.assert_allclose((bound-f)*u.prod(1)/(f*e[0]), rhs, rtol=0., atol=1.e-13)
        self.assertTrue(np.all(rhs >= 0.))
        cost, counts, e = envelope.quantized(p, ref, noise[0])
        model = power.geometry(5000188, "free")
        power.waveforms.check(model)
        w = contact.densities(model.positions, model.n, counts)
        B = w@w.T/model.n
        self.assertTrue(f < cost < f*10**(.00011/10))
        self.assertTrue(np.all(e/(noise[0]/cost+np.triu(B)@(counts*e/power.SIZE)) >= t-1.e-12))
        self.assertTrue(np.all(cost*e >= ref.max(0)-1.e-12))

    def test_exact_bank(self):
        import integer_optimum as opt
        model = power.geometry(5000163, "exact")
        power.waveforms.check(model)
        w = contact.densities(model.positions, model.n, opt.COUNTS)
        B = w@w.T/model.n
        np.testing.assert_allclose(B, np.array(opt.candidate_gram(), float), atol=1.e-13, rtol=0.)
        p, ref, noise = envelope.design()
        q = np.array(opt.COUNTS)/power.SIZE
        e = np.unique(power.powers("exact"))[::-1]
        t = (ref/(noise[0]+envelope.suffix(p*ref))).max(0)
        factor = max(np.max(ref/e), np.max(noise[0]/(e/t-np.triu(B)@(q*e))))
        self.assertAlmostEqual(10*np.log10(factor), .192377358162, places=10)
        self.assertLess(factor, envelope.quantized(p, ref, noise[0])[0])

    def test_profiles(self):
        for name in list(power.PLANS)+["new", "original", "robust", "integer", "free", "regret", "unaware", "common", "oracle_250_220", "ramp"]:
            e = power.powers(name)
            self.assertAlmostEqual(e.mean(), 1.)
            self.assertLessEqual(e.max(), power.PEAK+1.e-14)
        with self.assertRaises(ValueError):
            power.allocation([16384, 16384], [.5, None])


if __name__ == "__main__":
    unittest.main()
