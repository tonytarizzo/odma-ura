"""Enumeration and observational checks on fixed implementation fixtures, outside Job 045 trials."""
from importlib import import_module
from itertools import product
import unittest

import numpy as np

rr = import_module('jobs.045_polar_power.receivers')
from baselines.polar import PolarCode
from framework.polar_tractable import PolarScenario, Work


class PowerArms(unittest.TestCase):
    def test_pairing_and_equal_reduction(self):
        seed = 4811
        equal, _ = rr.setup(seed, 'equal')
        three, _ = rr.setup(seed, 'three')
        self.assertEqual((equal.b, equal.p, equal.code.n, equal.code.crc_bits, equal.B, equal.n), (86, 16384, 256, 16, 100, 30000))
        np.testing.assert_array_equal(equal.positions, three.positions)
        np.testing.assert_array_equal(equal.code.information, three.code.information)
        np.testing.assert_array_equal(equal.pattern_energy, np.ones(equal.p))
        self.assertAlmostEqual(three.pattern_energy.mean(), 1.)
        s0, imag0, labels0 = rr.observe(equal, seed, 270)
        s1, imag1, labels1 = rr.observe(three, seed, 270)
        self.assertEqual(s0.k, 250)
        np.testing.assert_array_equal(imag0, imag1)
        self.assertEqual(labels0, labels1)
        diff = np.zeros(equal.n)
        for w in labels0:
            p, x = equal.symbols(w)
            p1, z = three.symbols(w)
            self.assertEqual(p, p1)
            np.testing.assert_allclose(z, np.sqrt(three.pattern_energy[p]) * x, atol=1e-15)
            diff[equal.positions[p]] += z-x
        np.testing.assert_allclose(s1.y-s0.y, diff, rtol=1e-14, atol=3e-15)
        self.assertEqual(s1.noise_var, s0.noise_var)

    def test_soft_moments_direct(self):
        # Each other soft sign gives an independent two-point law in this Gaussian cavity approximation.
        pos = np.array([[0,1,3], [1,2,3], [0,2,3]])
        means = np.array([[.5, -.3, .8], [.2, -.9, -.1], [-.6, 0., .3]])
        raw = np.array([-.4,.6,1.1,-1.7])
        for levels in ([1.,1.,1.], [.64,.92,1.44]):
            amps = np.broadcast_to(np.sqrt(np.array(levels)/3)[:, None], pos.shape)
            llr = rr.paper_soft.cavity_llrs(raw, pos, amps, means, .17)
            for p, j in np.ndindex(pos.shape):
                colliders = [(q,k) for q,k in np.ndindex(pos.shape) if q!=p and pos[q,k]==pos[p,j]]
                patterns = list(product((-1,1),repeat=len(colliders)))
                masses = [np.prod([(1+s*means[q,k])/2 for s,(q,k) in zip(pattern,colliders)]) for pattern in patterns]
                values = np.array([sum(s*amps[q,k] for s,(q,k) in zip(pattern,colliders)) for pattern in patterns])
                avg = masses @ values
                var = masses @ (values-avg)**2
                self.assertAlmostEqual(llr[p,j], 2*amps[p,j]*(raw[pos[p,j]]-avg)/(.17+var), places=13)

    def test_complete_noiseless_actions_and_observation_only_selection(self):
        rng, p, n = np.random.default_rng(4812), 32, 768
        code = PolarCode(95, 128, 16, 128)
        pos = np.stack([rng.choice(n, 128, replace=False) for _ in range(p)])
        levels = np.array([.64,.92,1.44])[np.arange(p)*3//p]
        for energy in (np.ones(p), levels / levels.mean()):
            amps = np.broadcast_to(np.sqrt(energy / code.n)[:,None], pos.shape)
            model = rr.transfer.make_model(code, pos, amps, n)
            w = (11 << 95) | 79
            scenario = PolarScenario(model, model.waveform(w), 1, .0001)
            scenario.y.flags.writeable = False
            imag = np.zeros(n)
            imag.flags.writeable = False
            for arm in rr.ARMS:
                action, meta = rr.run_arm(arm, scenario, imag)
                self.assertEqual(action, {w:1})
                self.assertEqual(meta['calls'], sum(meta['calls_by_width'].values()))
                self.assertGreater(meta['calls'], 0)
            # Change only the observation. No sender label or prefix is supplied to the receiver.
            w2 = (19 << 95) | 27
            s2 = PolarScenario(model, model.waveform(w2), 1, .0001)
            action, meta = rr.paper_soft.run(s2, full_user=True)
            self.assertEqual(meta['soft']['patterns'], Work(model).patterns(s2.y, 1).tolist())
            self.assertEqual(action, {w2:1})
            self.assertEqual(rr.run_arm('soft', s2, imag)[0], action)


if __name__ == '__main__':
    unittest.main()
