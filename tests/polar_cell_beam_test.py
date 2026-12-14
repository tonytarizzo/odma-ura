"""Exhaustive small references for grouped multiset search and its conditional-moment approximation."""

from collections import Counter
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from diagnose_cell_beam import Cell, known_pattern_word_control, run
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario, sparse_readout


class CellBeamTest(unittest.TestCase):
    def setUp(self):
        self.model = PolarModel(PolarCode(2, 4, 0), np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
                                np.array([[1., 2., 3., 4.], [4., 3., 2., 1.]]) / np.sqrt(30), 5)

    def test_affine_moments_match_enumeration_through_every_split(self):
        model = self.model
        root = Cell((0, 1), tuple(model.keys), np.ones(4), 3)
        queue, leaves = [root], []
        while queue:
            cell = queue.pop()
            ids = [w for w in range(8) if cell.contains(model, w)]
            waveforms = np.stack([model.waveform(w) for w in ids])
            mu, cov = cell.moments(model, full=True)
            expected = waveforms.mean(0)
            np.testing.assert_allclose(mu, expected, atol=1e-14)
            np.testing.assert_allclose(cov, waveforms.T @ waveforms / len(ids) - np.outer(expected, expected), atol=1e-14)
            indices, local_mu, local_var = cell.moments(model)
            np.testing.assert_allclose(local_mu, mu[indices], atol=1e-14)
            np.testing.assert_allclose(local_var, np.diag(cov)[indices], atol=1e-14)
            if cell.leaf:
                self.assertEqual(ids, [cell.word(model)])
                leaves.extend(ids)
            else:
                key = next((g for g in cell.keys if g), None)
                children, rho = cell.split(key)
                self.assertAlmostEqual(rho, sum(children[0].contains(model, w) for w in ids) / len(ids))
                queue.extend(children)
        self.assertEqual(sorted(leaves), list(range(8)))

    def test_split_occupancy_moments_include_between_child_variation(self):
        model, m = self.model, 3
        cell = Cell((0, 1), tuple(model.keys), np.ones(4), 3)
        children, rho = cell.split()
        mu, cov = cell.moments(model, full=True)
        means, covariances = zip(*(child.moments(model, full=True) for child in children))
        average, raw_second = np.zeros(5), np.zeros((5, 5))
        for t in range(m + 1):
            probability = math.comb(m, t) * rho ** t * (1 - rho) ** (m - t)
            child_mu = t * means[0] + (m - t) * means[1]
            child_cov = t * covariances[0] + (m - t) * covariances[1]
            average += probability * child_mu
            raw_second += probability * (child_cov + np.outer(child_mu, child_mu))
        np.testing.assert_allclose(average, m * mu, atol=1e-14)
        np.testing.assert_allclose(raw_second - np.outer(average, average), m * cov, atol=1e-14)

    def test_unpruned_search_matches_full_multiset_posterior_including_repeats(self):
        model, k, variance = self.model, 2, .17
        sequences = list(itertools.combinations_with_replacement(range(8), k))
        for y in (2 * model.waveform(3), model.waveform(0) + model.waveform(6) + np.arange(5) / 13):
            logs = []
            for sequence in sequences:
                residual = y - sum((model.waveform(w) for w in sequence), np.zeros(5))
                logs.append(-residual @ residual / (2 * variance) - sum(math.lgamma(c + 1) for c in Counter(sequence).values()))
            expected, tails = sparse_readout(sequences, np.exp(logs - logsumexp(logs)), k)
            scenario = PolarScenario(model, y, k, variance)
            for priority in ('mass_entropy', 'density'):
                counts, meta = run(scenario, width=64, max_refinements=100, priority=priority)
                self.assertTrue(meta['complete'])
                self.assertFalse(meta['oracle_pattern_counts'])
                self.assertEqual(counts, expected)
                self.assertEqual(set(map(tuple, meta['states'])), set(sequences))
                np.testing.assert_allclose([v for _, row in meta['tail_probabilities'] for v in row],
                                           [v for _, row in tails for v in row], atol=1e-13)

    def test_final_source_mass_is_multinomial(self):
        scenario = PolarScenario(self.model, np.arange(5) / 10, 2, .3)
        def observer(step, cells, states, record):
            if all(cell.leaf for cell in cells.values()):
                for state in states:
                    expected = math.lgamma(3) - 2 * math.log(8) - sum(math.lgamma(c + 1) for c in state.counts.values())
                    self.assertAlmostEqual(state.log_prior, expected, places=13)
        run(scenario, width=64, max_refinements=100, observer=observer)

    def test_cap_and_pattern_oracle_are_explicit(self):
        scenario = PolarScenario(self.model, self.model.waveform(0), 1, .2)
        counts, meta = run(scenario, max_refinements=0)
        self.assertEqual(counts, {})
        self.assertFalse(meta['complete'])
        self.assertEqual(meta['reason'], 'refinement_cap')
        _, meta = run(scenario, pattern_counts={0: 1}, width=8)
        self.assertTrue(meta['oracle_pattern_counts'])
        self.assertTrue(meta['complete'])
        with self.assertRaises(ValueError):
            run(scenario, pattern_counts={0: 2})

    def test_even_full_covariance_gaussian_does_not_preserve_split_likelihood(self):
        # One scalar sign plus noise: refining to +/-1 is exact, while the parent Gaussian fills the gap at zero.
        sigma2, y = .1, 0.
        exact = logsumexp([-.5 * math.log(sigma2) - (y - sign) ** 2 / (2 * sigma2) for sign in (-1, 1)]) - math.log(2)
        matched = -.5 * math.log(1 + sigma2) - y * y / (2 * (1 + sigma2))
        self.assertGreater(matched - exact, 3.8)

    def test_exact_group_mass_can_discard_the_best_word_in_a_polar_fixture(self):
        model = PolarModel(PolarCode(2, 8, 4), np.arange(8)[None, :], np.full((1, 8), 1 / np.sqrt(8)), 8)
        phi = np.stack([model.waveform(w) for w in range(4)], axis=1)
        target = np.array([.399, .001, .3, .3])
        y = np.linalg.lstsq(phi.T, np.log(target), rcond=None)[0]
        logs = -np.sum((y[:, None] - phi) ** 2, axis=0) / 2
        posterior = np.exp(logs - logsumexp(logs))
        np.testing.assert_allclose(posterior, target, atol=1e-14)
        self.assertGreater(posterior[2:].sum(), posterior[:2].sum())
        self.assertEqual(np.argmax(posterior), 0)
        self.assertAlmostEqual(posterior.max() - posterior[2:].max(), .099, places=13)

    def test_known_pattern_word_control_matches_conditional_enumeration(self):
        model = self.model
        for supplied in ({0: 2}, {0: 1, 1: 1}):
            s = PolarScenario(model, np.arange(5) / 7, 2, .3)
            sequences = [words for words in itertools.combinations_with_replacement(range(8), 2)
                         if Counter(model.split(w)[0] for w in words) == supplied]
            logs = []
            for words in sequences:
                residual = s.y - sum((model.waveform(w) for w in words), np.zeros(5))
                logs.append(-residual @ residual / (.6) - sum(math.lgamma(c + 1) for c in Counter(words).values()))
            expected, _ = sparse_readout(sequences, np.exp(logs - logsumexp(logs)), 2)
            actual, meta = known_pattern_word_control(s, supplied, width=64)
            self.assertEqual(actual, expected)
            self.assertTrue(meta['oracle_pattern_counts'])


if __name__ == '__main__':
    unittest.main()
