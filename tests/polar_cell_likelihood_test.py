"""Independent finite references for affine polar-list mass bounds and grouped continuation queries."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario, bits, integer
from diagnose_cell_beam import Cell, State, gaussian_score
from diagnose_cell_likelihood import (affine_pair_scl, affine_sample, affine_scl, difference_constraints,
                                      exact_focus_score, one_cell_query, two_cell_query)


class CellLikelihoodTests(unittest.TestCase):
    def test_affine_lists_metrics_and_bounds_against_exhaustive_channel_mass(self):
        rng = np.random.default_rng(9105)
        for crc in (0, 4):
            code = PolarCode(4, 16, crc)
            payloads = np.array([bits(v, 4) for v in range(16)])
            for constraints in ((), ((9, 1),), ((9, 1), (6, 0)), ((9, 1), (6, 0), (15, 1)), ((1, 1), (2, 0), (4, 1), (8, 1))):
                legal = [j for j in range(16) if all(((q & j).bit_count() & 1) == v for q, v in constraints)]
                for scale in (0., .5, 5.):
                    llr = scale * rng.normal(size=code.n)
                    signs = 1 - 2 * code.encode(payloads).astype(int)
                    all_metrics = np.logaddexp(0., -llr * signs).sum(1)
                    exact = float(logsumexp(-all_metrics[legal]))
                    for width in (1, 2, 16):
                        words, metrics, meta = affine_scl(code, llr, constraints, width)
                        ids = [integer(word) for word in words]
                        self.assertEqual(len(ids), len(set(ids)))
                        self.assertTrue(set(ids) <= set(legal))
                        np.testing.assert_allclose(metrics, all_metrics[ids], atol=1e-11, rtol=0)
                        self.assertLessEqual(meta['log_mass_lower'], exact + 1e-11)
                        self.assertGreaterEqual(meta['log_mass_upper'], exact - 1e-11)
                        self.assertAlmostEqual(len(legal), 2 ** meta['free_bits'])
                        if width == 16:
                            self.assertTrue(meta['complete'])
                            self.assertEqual(set(ids), set(legal))
                            self.assertAlmostEqual(meta['log_mass_lower'], exact, places=11)
                            self.assertAlmostEqual(meta['log_mass_upper'], exact, places=11)

    def test_inconsistent_constraints_are_rejected(self):
        code = PolarCode(4, 8, 4)
        with self.assertRaises(ValueError):
            affine_scl(code, np.zeros(8), ((3, 0), (3, 1)))

    def test_sequential_proposal_and_list_complement_are_exact_by_enumeration(self):
        code, rng = PolarCode(4, 16, 4), np.random.default_rng(11)
        llr, constraints = rng.normal(size=16) * 3, ((13, 1),)
        legal = [v for v in range(16) if (v & 13).bit_count() & 1]
        payloads = np.array([bits(v, 4) for v in legal])
        _, log_q, log_ratio, _ = affine_sample(code, llr, constraints, len(legal), rng, payloads=payloads)
        self.assertAlmostEqual(float(np.exp(log_q).sum()), 1., places=12)
        self.assertLessEqual(float(log_ratio.max()), 0.)
        exact_log_mass = -np.logaddexp(0., -llr * (1 - 2 * code.encode(payloads).astype(int))).sum(1)
        np.testing.assert_allclose(log_q + log_ratio, exact_log_mass, atol=1e-11, rtol=0)
        words, _, meta = affine_scl(code, llr, constraints, width=2)
        listed = {integer(word) for word in words}
        omitted = [j for j, v in enumerate(legal) if v not in listed]
        reconstructed = np.logaddexp(meta['log_mass_lower'], logsumexp((log_q + log_ratio)[omitted]))
        self.assertAlmostEqual(reconstructed, logsumexp(exact_log_mass), places=12)
        draws, _, ratios, _ = affine_sample(code, llr, constraints, 256, rng)
        self.assertTrue(all(integer(word) in legal for word in draws))
        self.assertTrue(np.all(ratios <= 0))

    def fixture(self, k=1):
        model = PolarModel(PolarCode(3, 8, 4), np.arange(8)[None, :],
                           np.sqrt(np.arange(1, 9) / 36)[None, :], 8)
        scenario = PolarScenario(model, np.arange(8) / 7 - .3, k, .23)
        cell = Cell((0,), tuple(model.keys), np.ones(8), 7)
        return scenario, cell

    def state(self, scenario, cells, counts, prior=0.):
        mean, variance = np.zeros(scenario.model.n), np.full(scenario.model.n, scenario.noise_var)
        for i, count in counts.items():
            indices, mu, var = cells[i].moments(scenario.model)
            mean[indices] += count * mu
            variance[indices] += count * var
        return State(counts, mean, variance, prior, gaussian_score(scenario.y, mean, variance, prior))

    def test_one_cell_physical_normalization_and_split_consistency(self):
        scenario, cell = self.fixture()
        model = scenario.model
        cells = [cell, *cell.split(5)[0]]
        evidence = []
        for c in cells:
            state = self.state(scenario, {0: c}, {0: 1})
            legal = [w for w in range(8) if c.contains(model, w)]
            values = [-.5 * (model.n * math.log(scenario.noise_var)
                            + np.sum((scenario.y - model.waveform(w)) ** 2) / scenario.noise_var) for w in legal]
            expected = logsumexp(values) - math.log(len(legal))
            low, high, meta = one_cell_query(scenario, state, c, width=16)
            self.assertTrue(meta['complete'])
            self.assertAlmostEqual(low, expected, places=11)
            self.assertAlmostEqual(high, expected, places=11)
            evidence.append(low)
            low, high, meta = one_cell_query(scenario, state, c, width=1)
            self.assertLessEqual(low, expected + 1e-11)
            self.assertGreaterEqual(high, expected - 1e-11)
            restricted = logsumexp([values[legal.index(w)] for w in meta['words']]) - math.log(len(legal))
            self.assertAlmostEqual(low, restricted, places=11)
        self.assertAlmostEqual(evidence[0], logsumexp(evidence[1:]) - math.log(2), places=11)

    def test_two_discrete_copies_match_joint_likelihood_with_repeats(self):
        scenario, root = self.fixture(k=2)
        model = scenario.model
        children, _ = root.split(5)
        cells = {0: children[0], 1: children[1]}
        for counts in ({0: 2}, {0: 1, 1: 1}, {1: 2}):
            state = self.state(scenario, cells, counts, prior=-.7)
            slots = [i for i, count in counts.items() for _ in range(count)]
            legal = [[w for w in range(8) if cells[i].contains(model, w)] for i in slots]
            values = []
            for words in itertools.product(*legal):
                signal = sum((model.waveform(w) for w in words), np.zeros(model.n))
                values.append(-.7 - .5 * (model.n * math.log(scenario.noise_var)
                                           + np.sum((scenario.y - signal) ** 2) / scenario.noise_var))
            expected = logsumexp(values) - math.log(len(values))
            score, work = exact_focus_score(scenario, state, cells, (0, 1), order=2)
            self.assertAlmostEqual(score, expected, places=11)
            self.assertGreater(work, 0)

    def test_joint_affine_list_bounds_and_physical_normalization(self):
        scenario, root = self.fixture(k=2)
        model = scenario.model
        children, _ = root.split(5)
        for cells, counts in (({0: root}, {0: 2}), ({0: children[0], 1: children[1]}, {0: 1, 1: 1})):
            state = self.state(scenario, cells, counts)
            first, second = [cells[i] for i, count in counts.items() for _ in range(count)]
            expected, _ = exact_focus_score(scenario, state, cells, tuple(cells), order=2)
            for width, rule in itertools.product((1, 4, 64), ('joint', 'xor')):
                low, high, meta = two_cell_query(scenario, state, first, second, width, rule)
                self.assertLessEqual(low, expected + 1e-10)
                self.assertGreaterEqual(high, expected - 1e-10)
                self.assertTrue(all(first.contains(model, a) and second.contains(model, b) for a, b in meta['pairs']))
                if width == 64:
                    self.assertTrue(meta['complete'])
                    self.assertAlmostEqual(low, expected, places=10)
                    self.assertAlmostEqual(high, expected, places=10)
        code, rng = PolarCode(2, 4, 0), np.random.default_rng(31)
        channel = rng.normal(size=(4, 4))
        payloads, metrics, meta = affine_pair_scl(code, channel, ((), ((3, 1),)), width=32)
        encoded = code.encode(payloads)
        indices = (encoded[:, 0] << 1) | encoded[:, 1]
        normalized = channel - logsumexp(channel, axis=1, keepdims=True)
        expected = -normalized[np.arange(4)[None, :], indices].sum(1)
        np.testing.assert_allclose(metrics, expected, atol=1e-12, rtol=0)
        self.assertEqual(len(payloads), 8)
        self.assertTrue(meta['complete'])

    def test_projected_difference_cell_and_uniform_fiber_sizes(self):
        constraints = ((), ((9, 1),), ((9, 1), (6, 0)), ((3, 0), (12, 1)), ((1, 0), (2, 1), (4, 1), (8, 0)))
        for first, second in itertools.product(constraints, repeat=2):
            a = [v for v in range(16) if all(((q & v).bit_count() & 1) == rhs for q, rhs in first)]
            b = [v for v in range(16) if all(((q & v).bit_count() & 1) == rhs for q, rhs in second)]
            projected = difference_constraints(first, second, 4)
            actual = {x ^ y for x in a for y in b}
            expected = {d for d in range(16) if all(((q & d).bit_count() & 1) == rhs for q, rhs in projected)}
            self.assertEqual(actual, expected)
            sizes = [sum(x ^ d in b for x in a) for d in actual]
            self.assertEqual(len(set(sizes)), 1)
            self.assertEqual(len(actual) * sizes[0], len(a) * len(b))

    def test_large_payload_conditional_query_executes_without_dictionary(self):
        code = PolarCode(87, 512, 16)
        payload = np.random.default_rng(17).integers(0, 2, 87, dtype=np.uint8)
        value = integer(payload)
        constraints = [(q, (q & value).bit_count() & 1) for q in (1, 7, (1 << 86) | 5, (1 << 75) | 17)]
        llr = 12 * (1 - 2 * code.encode(payload).astype(int))
        words, metrics, meta = affine_scl(code, llr, constraints, width=4)
        self.assertEqual(integer(words[0]), value)
        self.assertEqual(meta['free_bits'], 83)
        self.assertFalse(meta['complete'])
        self.assertLessEqual(len(words), 4)


if __name__ == '__main__':
    unittest.main()
