"""Check the class-conditioned nuisance moments by summing all legal payloads."""
from importlib import import_module
import unittest

import numpy as np

from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario

receiver = import_module("jobs.046_unknown_load.class_receiver")


def fixture(project):
    rng = np.random.default_rng(466)
    groups = 3*np.arange(8) // 8
    code = PolarCode(7, 16, 8)
    pos = np.stack([rng.choice(np.arange(3, 40), 16, replace=False) for _ in groups])
    pos[:, 0] = groups
    m = PolarModel(code, pos, np.full(pos.shape, .25), 40)
    m.pattern_energy = np.array([.64, .92, 1.44])[groups]
    if project:
        m.amplitudes[:, 0] = 0
        m.amplitudes[:, 1:] = 1 / np.sqrt(15)
    m.amplitudes *= np.sqrt(m.pattern_energy[:, None])
    return m, groups


class ClassReceiverChecks(unittest.TestCase):
    def test_tagged_moments(self):
        for project in (False, True):
            m, groups = fixture(project)
            y = np.random.default_rng(631).normal(size=m.n)
            atoms = np.array([m.waveform(w) for w in range(1 << m.B)]).reshape(m.p, -1, m.n)
            left = np.array([4., 0., 2.])
            noise = .3
            scalar = noise + receiver._masses(left - np.eye(3)) @ np.array([.64, .92, 1.44]) / m.n
            law = receiver._Moments(m, groups, y, noise, left, scalar)
            marked = []
            for new in (None, 3, 1, 6):
                if new is not None:
                    marked.append(new)
                    law.identify(new, groups[new])
                    left[groups[new]] -= 1
                for p in sorted(set(range(m.p)) - set(marked)):
                    h = receiver._masses(left - np.eye(3)[groups[p]])
                    self.assertAlmostEqual(h.sum(), left.sum()-1)
                    self.assertTrue(np.all(h > 0))
                    mu, var = law.channel(p, groups[p], h)
                    for j, i in enumerate(m.positions[p]):
                        a, v = 0., noise
                        for c, count in enumerate(h):
                            ix = np.flatnonzero(groups == c)
                            free = ~np.isin(ix, marked + [p])
                            q = np.full(len(ix), 1/len(ix))
                            if free.any():
                                w = law.pi[ix[free], i % 8]
                                q[free] = free.mean() * w / w.sum()
                            z = atoms[ix, :, i]
                            mean = q @ z.mean(1)
                            a += count * mean
                            v += count * (q @ ((z - mean)**2).mean(1))
                        self.assertAlmostEqual(mu[j], a)
                        self.assertAlmostEqual(var[j], v)

    def test_no_blacklist_and_no_mutation(self):
        m, _ = fixture(True)
        y, prior = m.waveform(7), np.array([0, 1, 0])
        s = PolarScenario(m, y.copy(), 1, .001)
        accepted, meta = receiver.native(s, prior)
        self.assertEqual(accepted, {7: 0})
        self.assertEqual(meta["rounds"], [1])
        np.testing.assert_array_equal(s.y, y)
        np.testing.assert_array_equal(prior, [0, 1, 0])
        self.assertRaises(ValueError, receiver.native, s, [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
