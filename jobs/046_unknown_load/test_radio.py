"""Check the 100-bit observation boundary, in-frame measurements and count loss."""
from dataclasses import fields
from importlib import import_module
import unittest

import numpy as np
from scipy.stats import chi2

radio = import_module("jobs.046_unknown_load.radio")


class RadioChecks(unittest.TestCase):
    def test_counts(self):
        a, b, c = 0, 6000 << 86, 11000 << 86
        out = radio.score([a, a, b, c], {a: 1, b: 3})
        self.assertEqual(out, dict(miss=2, false=2, length=4, by_class=[1, 0, 1], membership=1))
        self.assertRaises(ValueError, radio.score, [], {1 << 100: 1})

    def test_allocation(self):
        rng = np.random.default_rng(46077)
        for k in range(12):
            legal = np.array([(a, b, k-a-b) for a in range(k+1) for b in range(k-a+1)])
            for y in rng.normal(size=(12, 3))*4:
                solution = radio.allocate(y, k)
                self.assertTrue(np.all(solution >= 0))
                self.assertEqual(solution.sum(), k)
                self.assertAlmostEqual(((solution-y)**2).sum(), ((legal-y)**2).sum(1).min())

    def test_public_model_and_pilots(self):
        self.assertEqual([f.name for f in fields(radio.Observation)], ["model", "y", "noise_var", "slots"])
        self.assertAlmostEqual(chi2.sf(radio.IDLE_LIMIT, radio.N), .005)
        for slots in (1, 3):
            model = radio.geometry(46099, slots)
            np.testing.assert_allclose(model.pattern_energy, radio.LEVELS[radio.GROUP])
            self.assertLessEqual(model.amplitudes.max()**2, radio.LEVELS.max()/radio.M+1e-14)
            obs, labels = radio.transmit(model, slots, 46098, 53, 2.7)
            z, _ = radio.transmit(model, slots, 46098, 0, 2.7)
            clean = radio.Observation(model, obs.y-z.y, obs.noise_var, slots)
            count, classes = radio.estimate(clean)
            self.assertAlmostEqual(count, 53.)
            if slots == 3:
                np.testing.assert_allclose(classes, np.bincount([radio.GROUP[w >> 86] for w in labels], minlength=3))
            projected = radio.project(obs, 50)
            self.assertEqual(projected.k, 50)
            self.assertTrue(np.all(model.amplitudes[:, 0] > 0))
            self.assertTrue(np.all(projected.model.amplitudes[:, 0] == 0))
            self.assertAlmostEqual(projected.model.pattern_energy.mean(), 1.)
            self.assertTrue(np.all(projected.y[:3] == 0))
            np.testing.assert_allclose(projected.y[3:]/np.sqrt(projected.noise_var), obs.y[3:]/np.sqrt(obs.noise_var))
            quiet = radio.Observation(model, np.zeros_like(obs.y), obs.noise_var, slots)
            action, meta = radio.run(quiet)
            self.assertTrue(meta["idle"] and not action)
