"""Finite factor-graph and message-passing checks; no claim of exact loopy polar inference."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_bp import ParityGraph, belief_propagation, check_messages, guided_words, polar_graph, project_payload


class CellBPTests(unittest.TestCase):
    def test_xor_messages_include_affine_rhs_and_zero_inputs(self):
        incoming = np.array([[0., 1., -2.], [2., -1., .4], [.2, 0., 0.]])
        rhs = np.array([0, 1, 1])
        actual = check_messages(incoming, rhs)
        for j in range(len(incoming)):
            for target in range(3):
                mass = np.zeros(2)
                for values in itertools.product((0, 1), repeat=3):
                    if sum(values) % 2 != rhs[j]:
                        continue
                    weight = np.prod([expit((1 - 2 * values[k]) * incoming[j, k]) for k in range(3) if k != target])
                    mass[values[target]] += weight
                self.assertAlmostEqual(actual[j, target], np.log(mass[0] / mass[1]), places=12)

    def test_tree_bp_matches_exact_marginals(self):
        graph = ParityGraph.build(5, ((0, 1, 2), (2, 3, 4)), (0, 1))
        prior = np.array([.3, -1., 1.4, -.6, .7])
        words = np.array([v for v in itertools.product((0, 1), repeat=5) if graph.violations(np.array(v)) == 0])
        logs = ((1 - 2 * words) * prior).sum(1) / 2
        probs = np.exp(logs - logsumexp(logs))
        expected = probs @ words
        snapshots, _ = belief_propagation(graph, prior, iterations=5, damping=1., checkpoints=(5,))
        np.testing.assert_allclose(expit(-snapshots[5]['llr']), expected, atol=1e-12, rtol=0)

    def test_polar_graph_reproduces_every_small_encoded_word_and_constraints(self):
        code = PolarCode(4, 16, 4)
        constraints = ((9, 1), (6, 0))
        graph, symbols, operations = polar_graph(code, constraints)
        for v in range(16):
            payload = bits(v, 4)
            values = np.zeros(graph.variables, dtype=np.uint8)
            values[:4] = payload
            for a, b, c in operations:
                values[c] = values[a] ^ values[b]
            encoded = np.zeros(code.n, dtype=np.uint8)
            active = symbols >= 0
            encoded[active] = values[symbols[active]]
            np.testing.assert_array_equal(encoded, code.encode(payload))
            expected = sum(((q & v).bit_count() & 1) != value for q, value in constraints)
            self.assertEqual(graph.violations(values), expected)
            projected = integer(project_payload(code, payload, constraints))
            self.assertTrue(all(((q & projected).bit_count() & 1) == value for q, value in constraints))

    def test_guidance_returns_legal_words_and_declares_approximation(self):
        code = PolarCode(4, 16, 4)
        constraints = ((9, 1),)
        target = bits(1, 4)
        llr = 8 * (1 - 2 * code.encode(target).astype(int))
        words, meta = guided_words(code, llr, constraints, polar_graph(code, constraints), width=4,
                                   iterations=10, checkpoints=(2, 5, 10))
        self.assertIn(1, list(map(integer, words)))
        self.assertTrue(all((integer(v) & 9).bit_count() & 1 for v in words))
        self.assertTrue(meta['proposal_only'])
        self.assertFalse(meta['physical_mass_from_modified_llrs'])
        self.assertFalse(meta['bp']['exact_on_loopy_graph'])

    def test_reparameterized_graph_has_identical_code_and_cell_constraints(self):
        rng = np.random.default_rng(45012)
        for b, n, crc in ((4, 16, 4), (87, 512, 16)):
            code = PolarCode(b, n, crc)
            constraints = ((9, 1), (6, 0))
            payloads = np.array([bits(v, b) for v in range(16)]) if b == 4 else rng.integers(0, 2, (16, b), dtype=np.uint8)
            graph, symbols, operations = polar_graph(code, constraints, 'balanced_reverse')
            for payload in payloads:
                values = np.zeros(graph.variables, dtype=np.uint8)
                values[:b] = payload
                for a, c, out in operations:
                    values[out] = values[a] ^ values[c]
                actual = np.zeros(n, dtype=np.uint8)
                active = symbols >= 0
                actual[active] = values[symbols[active]]
                np.testing.assert_array_equal(actual, code.encode(payload))
                expected = sum(((q & integer(payload)).bit_count() & 1) != rhs for q, rhs in constraints)
                self.assertEqual(graph.violations(values), expected)


if __name__ == '__main__':
    unittest.main()
