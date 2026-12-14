"""Exact source/likelihood checks for the fixed derivative-supercode pattern score."""

from itertools import product
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_pattern_evidence import PatternEvidence, _raw_scores
from framework.polar_tractable import PolarModel


def binary(k):
    return ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.uint8)


class PatternEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = PolarCode(87, 512, 16)
        cls.scorer = PatternEvidence(cls.code)

    def test_exact_finite_source_and_raw_likelihood_with_constant_coordinate(self):
        characters = np.array([1, 2, 3, 1])
        image = binary(2) @ np.array([[1, 0], [0, 1], [1, 1], [1, 0]]).T % 2
        relaxed = []
        for d in image:
            for kernel in product((0, 1), repeat=3):
                left = np.array([0, *kernel], dtype=np.uint8)
                relaxed.append(np.r_[left, left ^ d])
        relaxed = np.array(relaxed)
        control = np.c_[np.zeros(128, dtype=np.uint8), binary(7)]
        self.assertEqual(len(set(map(tuple, relaxed))), 32)
        self.assertEqual(len(relaxed) // len(image), 8)
        self.assertAlmostEqual(np.full(len(relaxed), 1 / len(relaxed)).sum(), 1.)
        rng = np.random.default_rng(3819)
        for _ in range(16):
            amplitudes = rng.uniform(.1, 1, 8)
            amplitudes /= np.linalg.norm(amplitudes)
            variances = rng.uniform(.1, 1, 8)
            observed = rng.normal(size=8)
            fields = amplitudes * observed / variances
            energy = np.sum(amplitudes**2 / (2 * variances))
            code_bf, independent_bf = _raw_scores(fields[None, :], energy, characters, 2)
            direct = logsumexp((1 - 2 * relaxed.astype(float)) @ fields) - np.log(len(relaxed)) - energy
            independent = logsumexp((1 - 2 * control.astype(float)) @ fields) - np.log(len(control)) - energy
            self.assertAlmostEqual(code_bf[0], direct, places=12)
            self.assertAlmostEqual(independent_bf[0], independent, places=12)

    def test_actual_raw_mixture_matches_all2048_projected_words(self):
        image = self.code.encode(np.pad(binary(11), ((0, 0), (0, 76))))
        derivative = image[:, :256] ^ image[:, 256:]
        self.assertEqual(len(set(map(tuple, derivative))), 2048)
        rng = np.random.default_rng(7149)
        for fields in (np.zeros(512), rng.normal(size=512), np.linspace(-1e4, 1e4, 512)):
            left, right = fields[:256], fields[256:]
            signs = 1 - 2 * derivative.astype(float)
            local = np.logaddexp(left + signs * right, -left - signs * right) - np.log(2.)
            local[:, 0] = left[0] + signs[:, 0] * right[0]
            direct = logsumexp(local.sum(axis=1)) - 11 * np.log(2.) - 3.5
            code_bf, independent_bf = _raw_scores(fields[None, :], 3.5, self.scorer.characters, 11)
            self.assertTrue(np.isfinite(code_bf[0]) and np.isfinite(independent_bf[0]))
            self.assertAlmostEqual(code_bf[0], direct, places=8)

    def test_code_correction_contains_information_beyond_energy_and_constant(self):
        fields = np.ones((2, 512))
        fields[1, 1] = -1
        code_bf, independent_bf = _raw_scores(fields, 0., self.scorer.characters, 11)
        np.testing.assert_array_equal(abs(fields[0]), abs(fields[1]))
        self.assertEqual(independent_bf[0], independent_bf[1])
        self.assertGreater(code_bf[0] - code_bf[1], .5)

    def test_all_pattern_api_batching_centering_and_work(self):
        rng = np.random.default_rng(8712)
        positions = np.stack([rng.choice(600, 512, replace=False) for _ in range(4)])
        amplitudes = rng.uniform(.8, 1.2, (4, 512))
        amplitudes /= np.linalg.norm(amplitudes, axis=1, keepdims=True)
        model = PolarModel(self.code, positions, amplitudes, 600)
        residual, mean = rng.normal(size=600), rng.normal(0, .1, size=600)
        reference = PatternEvidence(self.code, 1).scores(model, residual, .8, mean)
        actual = PatternEvidence(self.code, 3).scores(model, residual, .8, mean)
        np.testing.assert_allclose(actual[0], reference[0], rtol=0, atol=1e-13)
        np.testing.assert_allclose(actual[1], reference[1], rtol=0, atol=1e-13)
        centered = self.scorer.scores(model, residual - mean, .8, np.zeros(600))
        np.testing.assert_allclose(centered[0], actual[0], rtol=0, atol=1e-13)
        self.assertEqual(actual[0].shape, (4,))
        self.assertEqual(actual[2]["patterns_scored"], 4)
        self.assertEqual(actual[2]["fwht_additions"], 4 * 11 * 2048)
        self.assertEqual(actual[2]["batch_count"], 2)
        for variance in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                self.scorer.scores(model, residual, variance, mean)
        with self.assertRaises(ValueError):
            self.scorer.scores(model, residual, .8, mean[:-1])

    def test_frozen_encoder_and_layout_guards(self):
        self.assertEqual(self.scorer.metadata["fixed_coordinate"], 0)
        self.assertEqual(self.scorer.metadata["relaxed_dimension"], 266)
        self.assertEqual(self.scorer.metadata["retained_constraints_beyond_control"], 245)
        with self.assertRaises(ValueError):
            PatternEvidence(PolarCode(6, 32, 8))
        changed = PolarCode(87, 512, 16)
        changed.information[0] -= 1
        with self.assertRaises(ValueError):
            PatternEvidence(changed)
        with self.assertRaises(ValueError):
            PatternEvidence(self.code, 1.5)


if __name__ == "__main__":
    unittest.main()
