"""Physical invariants and shaped-chip likelihood checks independent of the batch code."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from waveforms import GROUP, LEVELS, M, N, P, PEAK, check, geometry, paired, powers, radio
from occupancy_model import Occupancy, offset


class Waveforms(unittest.TestCase):
    def test_power(self):
        names = ("base", "lift", "stair", "few", "many", "two", "ramp", "tilt", "tight", "flow", "bridge", "middle")
        for name in (*names, "softpeak", "restore", "balance"):
            e = powers(name)
            self.assertEqual(e.shape, (P,))
            self.assertAlmostEqual(e.mean(), 1.)
            self.assertLessEqual(e.max(), PEAK+1e-14)
            self.assertTrue(np.all(np.diff(e) >= 0))

    def test_chip_energies(self):
        seed = 4900017
        m = geometry(seed, "base-hot")
        check(m)
        np.testing.assert_allclose(m.pattern_energy, LEVELS[GROUP], rtol=1e-13)
        np.testing.assert_allclose(m.amplitudes[:, 32::32]**2, PEAK/M)
        original = geometry(seed, "base")
        np.testing.assert_array_equal(m.positions, original.positions)
        a, u = radio.transmit(m, 0, seed, 12, 2.50)
        b, v = radio.transmit(original, 0, seed, 12, 2.50)
        self.assertEqual(u, v)
        for w in u:
            a.y[:] -= m.waveform(w)
            b.y[:] -= original.waveform(w)
        np.testing.assert_allclose(a.y, b.y, atol=1e-15)

    def test_count_site(self):
        import activity
        base = geometry(4909091, activity.WINNER)
        m = activity.pilot_model(base)
        check(m)
        np.testing.assert_array_equal(m.positions[:, 1:], base.positions[:, 1:])
        np.testing.assert_allclose(m.pattern_energy, base.pattern_energy, atol=1e-13)
        self.assertTrue(np.all(m.positions[:, 0] == 0))
        self.assertAlmostEqual(m.amplitudes[:, 0].min()**2, 1.38/M)
        for k in (0, 1, 4, 250):
            obs, sent = radio.transmit(m, 1, 4909191+k, k, 2.4)
            data = activity.data_only(obs)
            residual = activity.subtract(data, Counter(sent))
            z = np.random.default_rng([46102, 4909191+k]).standard_normal(m.n)
            np.testing.assert_allclose(residual[1:], z[1:]*np.sqrt(data.noise_var), atol=1e-13)
            self.assertEqual(residual[0], 0.)
            self.assertAlmostEqual(obs.y[0], k*m.amplitudes[0, 0]+z[0]*np.sqrt(obs.noise_var))
            if k <= 1:
                out, meta = activity.run(obs)
                self.assertEqual(out, Counter(sent))
                self.assertEqual(meta["estimate"], k)

    def test_screen_limit(self):
        from code_design import Tree, feedback
        from screen import Compact
        from waveforms import make, PolarCode
        rng = np.random.default_rng(490290)
        pos = np.stack([np.sort(rng.choice(N, M, replace=False)) for _ in range(1024)])
        model = make(PolarCode(86, M, 16, 128), pos, np.repeat([.7, 1.30], 512))
        obs = radio.Observation(model, rng.normal(0., np.sqrt(.003+66/N), N), .003, 0)
        scenario, law = radio.project(obs, 70), Tree(model.code)
        y = obs.y.copy()
        with patch.object(feedback, "Derivative", lambda maximum: law):
            full = feedback.Feedback(scenario, y, 70, True, method="joint")
            compact = Compact(scenario, y, 70, True, method="joint", factor=32)
        np.testing.assert_allclose(full.rank, compact.rank, atol=1e-13)
        for p in np.argsort(-full.rank)[:4]:
            np.testing.assert_allclose(compact.llr(p, True), full.llr(p, True), atol=1e-13)
            self.assertAlmostEqual(compact.positive, full.positive)
            full.identify(p)
            compact.identify(p)
            y[pos[p]] -= model.amplitudes[p]

    def test_nonuniform(self):
        rng = np.random.default_rng(4900088)
        n, size, q = 85, 8, 36
        pos = np.stack([rng.choice(n, size, replace=False) for _ in range(q)])
        e = np.repeat(LEVELS, q//3)
        amp = np.sqrt(e[:, None]*[.01, .3, .17, .07, .05, .16, .1, .14])
        mean = np.bincount(pos[:, 0], weights=amp[:, 0], minlength=n)/q
        model = SimpleNamespace(n=n, p=q, code=SimpleNamespace(n=size), mean=mean, pattern_energy=e,
                                positions=pos, amplitudes=amp)
        y, noise = rng.standard_normal(n), .07
        y *= np.sqrt((20+n*noise)/(y@y))
        s = radio.Observation(model, y, noise, 0)
        with patch.object(radio, "N", n):
            power = radio.estimate(s)[0]
            bank = Occupancy(s, y, 18)
        u = np.maximum(0., power-e)[:, None]
        v = noise+u/n
        f = amp*(y[pos]-u*mean[pos])/v
        terms = np.log(np.cosh(f))
        terms[:, 0] = f[:, 0]
        terms -= amp**2/(2*v)
        expected = terms.sum(1)
        np.testing.assert_allclose(bank.rank, expected, atol=1e-13)
        prob = expit(expected[:, None]-terms+offset(expected, e, power))
        np.testing.assert_allclose(bank.pi, prob, atol=1e-13)
        for tag in (5, 16, 31):
            mu, var = np.zeros(n), np.full(n, noise)
            for i in range(q):
                if i == tag or bank.cleared[i]:
                    continue
                mu[pos[i, 0]] += amp[i, 0]*prob[i, 0]
                var[pos[i]] += amp[i]**2*prob[i]
                var[pos[i, 0]] -= (amp[i, 0]*prob[i, 0])**2
            a, b = bank.without(tag)
            np.testing.assert_allclose(a, (y-mu)[pos[tag]], atol=1e-14)
            np.testing.assert_allclose(b, var[pos[tag]], atol=1e-14)
            bank.identify(tag)

    def test_quadratic(self):
        from itertools import product
        from quadratic import Moments, check_risks
        at = np.array([[0, 1, 2], [1, 3, 4], [0, 2, 3], [2, 1, 4]])
        amp = np.array([[.4, .5, .6], [.7, .5, .6], [.5, .4, .6], [.6, .7, .4]])
        n, s = 5, .08
        model = SimpleNamespace(positions=at, amplitudes=amp, n=n, p=len(at))
        m = Moments(model, s)
        reports = []
        for k, x, y in product(range(4), (-1, 1), (-1, 1)):
            row = np.zeros(n)
            row[at[k]] = amp[k]*[1., x, y]
            reports.append(row)
        reports = np.array(reports)
        i, j = np.triu_indices(n, 1)
        basis = np.eye(n)[i, :, None]*np.eye(n)[j, None, :]
        A = np.concatenate([np.array([np.diag(x) for x in np.eye(n)]), np.zeros((n, n, n)), basis+basis.transpose(0, 2, 1)])
        B = np.pad(np.eye(n), ((n, len(i)), (0, 0)))
        indices = np.r_[np.arange(n), m.sites+n,
                        2*n+np.flatnonzero(np.isin(i, m.sites) & np.isin(j, m.sites))]

        def dense(k):
            # Average over every ordered sum. Integrate the Gaussian terms for each signal separately.
            z = np.zeros((1, n))
            for _ in range(k):
                z = (z[:, None, :]+reports).reshape(-1, n)
            atoms = np.einsum("ni,kij,nj->nk", z, A, z)+z @ B.T
            h = 2*np.einsum("kiq,ji->jkq", A, z)+B
            noise = s*np.einsum("jki,jli->kl", h, h)/len(z)+2*s*s*np.einsum("kij,lij->kl", A, A)
            return atoms.mean(0), (atoms-atoms.mean(0)).T @ (atoms-atoms.mean(0))/len(z)+noise

        moments = [dense(k) for k in range(4)]
        for k, (_, cov) in enumerate(moments):
            M = np.column_stack([m.multiply(t, k) for t in np.eye(m.size)])
            np.testing.assert_allclose(M, cov[np.ix_(indices, indices)], atol=1e-12)
        constraints = np.array([moments[1][0], moments[2][0]]).T
        solved = np.linalg.solve(moments[3][1], constraints)
        want = solved @ np.linalg.solve(constraints.T @ solved, [1., 2.])
        t, gap = m.solve(3)
        full = np.zeros_like(want)
        full[indices] = t
        np.testing.assert_allclose(full, want, atol=1e-9)
        self.assertLess(gap, 1e-10)
        np.testing.assert_allclose(m.profile(t, 3), [full @ h @ full for _, h in moments], atol=1e-12)
        for y in reports:
            self.assertAlmostEqual(m.evaluate(t, y), full @ (np.einsum("kij,i,j->k", A, y, y)+B @ y-s*np.trace(A, axis1=1, axis2=2)))

        from quadratic import adjacent, minimax, mixture
        t, shift, risks, prior, lower, _ = minimax(m, 3)
        H = np.zeros((len(full)+1, len(full)+1))
        rhs = np.zeros(len(full)+1)
        for k, (mean, cov) in enumerate(moments):
            x = np.r_[1., mean]
            H += prior[k]*(np.outer(x, x)+np.pad(cov, ((1, 0), (1, 0))))
            rhs += prior[k]*k*x
        full[:] = 0.
        full[indices] = t
        np.testing.assert_allclose(np.r_[shift, full], np.linalg.solve(H, rhs), atol=1e-8)
        true = [full @ cov @ full + (shift+full@mean-k)**2 for k, (mean, cov) in enumerate(moments)]
        np.testing.assert_allclose(risks, true, atol=1e-10)
        check_risks(model, m, t, shift, true)
        self.assertLess(max(true)-lower, 2e-5)

        rng = np.random.default_rng(4900197)
        k = np.arange(321, dtype=float)
        for _ in range(5):
            pi = rng.dirichlet(np.ones(len(k)))
            q = adjacent(pi)
            self.assertLessEqual(np.count_nonzero(q), 4)
            for j in range(4):
                np.testing.assert_allclose(q@(k**j), pi@(k**j))
            self.assertGreaterEqual(q@(k**4), pi@(k**4))
            y = rng.normal(size=m.size)
            np.testing.assert_allclose(m.multiply(y, mixture(k, pi)), sum(p*m.multiply(y, i) for i, p in enumerate(pi)))
