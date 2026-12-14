"""Independent complete-node enumeration and full relaxed-prefix checks for boundary pruning."""

from itertools import product
import unittest

import numpy as np

from baselines.polar import PolarCode, append_crc, polar_transform
from framework.polar_rate_one_boundary import ACTUAL_NODES, RateOneBoundaryPolarCode, _boundary_update


def enumerated_boundary(alpha, metrics, limit):
    rows = []
    for parent in range(len(alpha)):
        hard = (alpha[parent] < 0).astype(np.uint8)
        order = sorted(range(alpha.shape[1]), key=lambda j: (abs(alpha[parent, j]), j))
        base = float(metrics[parent]+np.logaddexp(0., -np.abs(alpha[parent])).sum())
        for beta in product((0, 1), repeat=alpha.shape[1]):
            mask, value = 0, base
            for rank, coordinate in enumerate(order):
                if beta[coordinate] != hard[coordinate]:
                    mask |= 1 << rank
                    value += float(abs(alpha[parent, coordinate]))
            rows.append((value, parent, mask, beta))
    rows.sort(key=lambda row: row[:3])
    rows = rows[:limit]
    beta = np.asarray([row[3] for row in rows], dtype=np.uint8)
    u = np.array([[sum(word[i] for i in range(len(word)) if (i & j) == j) % 2
                   for j in range(len(word))] for word in beta], dtype=np.uint8)
    return beta, u, np.array([row[0] for row in rows]), np.array([row[1] for row in rows])


def direct_prefix_policy(code, llr):
    """Enumerate all relaxed full inputs; change only the declared block-pruning boundaries."""
    identifiers = np.arange(1 << code.n, dtype=np.uint64)
    u = ((identifiers[:, None] >> np.arange(code.n-1, -1, -1, dtype=np.uint64)) & 1).astype(np.uint8)
    x = np.array([[sum(word[i] for i in range(code.n) if (i & j) == j) % 2 for j in range(code.n)]
                  for word in u], dtype=np.uint8) if code.n <= 8 else polar_transform(u)
    weights = np.exp(-np.logaddexp(0., -(1.-2.*x)*llr[None, :]).sum(axis=1))
    payload_positions = set(map(int, code.information[:code.payload_bits]))
    nodes = {}

    def find(start, width):
        if all(not code.frozen[j] for j in range(start, start+width)):
            if width > 1 and any(j in payload_positions for j in range(start, start+width)):
                nodes[start] = width
            return
        if width > 1:
            find(start, width//2)
            find(start+width//2, width//2)

    find(0, code.n)
    assert tuple(nodes.items()) == code.boundary_nodes
    prefixes, index = [0], 0
    while index < code.n:
        width = nodes.get(index, 1)
        depth = index+width
        choices = range(1 << width) if index in nodes or not code.frozen[index] else (0,)
        candidates = [(prefix << width) | suffix for prefix in prefixes for suffix in choices]
        groups = (identifiers >> np.uint64(code.n-depth)).astype(np.int64)
        masses = np.bincount(groups, weights=weights, minlength=1 << depth)
        if index in nodes or not code.frozen[index]:
            candidates.sort(key=lambda prefix: -masses[prefix])
            candidates = candidates[:code.list_size]
        prefixes, index = candidates, depth
    data = u[prefixes][:, code.information]
    payload = data[:, :code.payload_bits]
    valid = np.all(append_crc(payload, code.crc_bits) == data, axis=1)
    selected = np.asarray(prefixes)[valid]
    order = np.argsort(-weights[selected], kind='stable')
    return payload[valid][order], -np.log(weights[selected][order])


class RateOneBoundaryTest(unittest.TestCase):
    def test_heap_equals_independent_all_word_order_including_float_ties(self):
        families = [
            (np.zeros((2, 2)), np.array([0., 0.])),
            (np.array([[.5, -.5, 0., 1.], [-.25, 0., .25, -1.]]), np.array([.5, .25])),
            (np.array([[0., 2.**-54, -2.**-53, 1.], [-0., 2.**-54, 2.**-53, -1.]]), np.ones(2)),
            (np.array([[1e100, -1e-100, 2.**-40, -2.**30],
                       [-1e100, 1e-100, -2.**-40, 2.**30]]), np.array([2.**50, 2.**50+1.])),
            (np.array([[(-1)**j*(j+1)/8 for j in range(8)],
                       [(-1)**(j+1)*(8-j)/16 for j in range(8)]]), np.array([0., .75]))]
        for alpha, metrics in families:
            before_alpha, before_metrics = alpha.copy(), metrics.copy()
            total = len(alpha)*(1 << alpha.shape[1])
            for limit in sorted({1, 2, 5, 16, total, total+1}):
                with self.subTest(width=alpha.shape[1], limit=limit, alpha=alpha.tolist()):
                    actual = _boundary_update(alpha, metrics, limit)
                    expected = enumerated_boundary(alpha, metrics, limit)
                    for left, right in zip(actual[:4], expected, strict=True):
                        np.testing.assert_array_equal(left, right)
                    beta, u, values, origins, work = actual
                    direct = metrics[origins]+np.logaddexp(0., -(1.-2.*beta)*alpha[origins]).sum(axis=1)
                    np.testing.assert_allclose(values, direct, atol=5e-12, rtol=5e-12)
                    np.testing.assert_array_equal(polar_transform(u), beta)
                    self.assertLessEqual(work['heap_pushes'], len(alpha)+2*len(beta))
                    self.assertLessEqual(work['heap_child_pushes'], 2*len(beta))
                    self.assertLessEqual(work['maximum_heap'], len(alpha)+len(beta))
                    self.assertEqual(work['outputs'], min(limit, total))
            np.testing.assert_array_equal(alpha, before_alpha)
            np.testing.assert_array_equal(metrics, before_metrics)

    def test_parent_constants_and_enclosing_ancestry_are_retained(self):
        alpha = np.array([[0., 0.], [10., 10.]])
        beta, u, metrics, origins, _ = _boundary_update(alpha, np.array([0., .5]), 3)
        self.assertEqual(origins[0], 1)
        self.assertAlmostEqual(metrics[0], .5+2*np.logaddexp(0., -10.))
        histories = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        left = polar_transform(histories)[origins]
        assembled_beta = np.concatenate((left ^ beta, beta), axis=1)
        assembled_u = np.concatenate((histories[origins], u), axis=1)
        np.testing.assert_array_equal(polar_transform(assembled_u), assembled_beta)
        tied = _boundary_update(np.zeros((2, 2)), np.zeros(2), 5)
        np.testing.assert_array_equal(tied[3], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(tied[0], [[0, 0], [1, 0], [0, 1], [1, 1], [0, 0]])

    def test_complete_small_decoder_matches_independent_future_sums(self):
        for payload_bits, n, crc in ((2, 8, 4), (4, 8, 4), (2, 16, 8)):
            llr = np.array([np.sin(j+.23)*2.3+(j+1)*.017 for j in range(n)])
            for limit in (1, 4, 16, 1 << (payload_bits+crc)):
                code = RateOneBoundaryPolarCode(payload_bits, n, crc, limit)
                before = llr.copy()
                expected, expected_metrics = direct_prefix_policy(code, llr)
                payloads, metrics = code.decode_list(llr)
                np.testing.assert_array_equal(payloads, expected)
                np.testing.assert_allclose(metrics, expected_metrics, atol=5e-12, rtol=5e-12)
                np.testing.assert_array_equal(llr, before)
                self.assertEqual([(row['start'], row['width']) for row in code.last_work['nodes']], list(code.boundary_nodes))
                if limit == 1 << (payload_bits+crc):
                    self.assertEqual(len(payloads), 1 << payload_bits)

    def test_reachable_root_can_help_or_harm_terminal_parity_CRC(self):
        for odds, expected_ordinary, expected_boundary, valid_counts in (
            ((.9, 1.2, 1000., 1.25), [[1, 0, 0, 0], [1, 1, 0, 0]], [[1, 0, 0, 0], [0, 0, 0, 0]], (0, 1)),
            ((5/6, 10/9, 5/4, 1000.), [[1, 0, 0, 0], [0, 0, 0, 0]], [[1, 0, 0, 0], [1, 1, 0, 0]], (1, 0))):
            llr = np.log(odds)
            original, candidate = PolarCode(4, 4, 0, 2), RateOneBoundaryPolarCode(4, 4, 0, 2)
            old, _ = original.decode_list(llr)
            new, metrics = candidate.decode_list(llr)
            xold, xnew = original.encode(old), candidate.encode(new)
            np.testing.assert_array_equal(xold, expected_ordinary)
            np.testing.assert_array_equal(xnew, expected_boundary)
            self.assertEqual((int((xold[:, 0] == 0).sum()), int((xnew[:, 0] == 0).sum())), valid_counts)
            direct = np.logaddexp(0., -(1.-2.*xnew)*llr).sum(axis=1)
            np.testing.assert_allclose(metrics, direct, atol=5e-12, rtol=5e-12)

    def test_actual_encoder_layout_noiseless_recovery_and_direct_metrics(self):
        code, original = RateOneBoundaryPolarCode(87, 512, 16, 128), PolarCode(87, 512, 16, 128)
        self.assertEqual(code.boundary_nodes, ACTUAL_NODES)
        self.assertNotIn((496, 16), code.boundary_nodes)
        np.testing.assert_array_equal(code.encode(np.eye(87, dtype=np.uint8)), original.encode(np.eye(87, dtype=np.uint8)))
        for payload in (np.zeros(87, dtype=np.uint8), np.arange(87, dtype=np.uint8) % 2):
            llr = 20.*(1.-2.*original.encode(payload))
            before = llr.copy()
            returned, metrics = code.decode_list(llr)
            self.assertTrue(any(np.array_equal(row, payload) for row in returned))
            direct = np.logaddexp(0., -(1.-2.*original.encode(returned))*llr).sum(axis=1)
            np.testing.assert_allclose(metrics, direct, atol=5e-12, rtol=5e-12)
            np.testing.assert_array_equal(llr, before)
            self.assertEqual(code.last_work['boundary_calls'], 19)
            self.assertLessEqual(code.last_work['maximum_heap'], 256)
            self.assertLessEqual(code.last_work['heap_pushes'],
                                 code.last_work['input_paths']+2*code.last_work['heap_pops'])
            self.assertGreater(code.last_work['maximum_node_array_bytes'], 0)

    def test_invalid_inputs_fail_without_fallback(self):
        for alpha, metrics in ((np.zeros((0, 2)), np.zeros(0)), (np.zeros((1, 3)), np.zeros(1)),
                               (np.full((1, 2), np.inf), np.zeros(1)), (np.zeros((1, 2)), np.array([np.nan]))):
            with self.assertRaises(ValueError):
                _boundary_update(alpha, metrics, 2)
        for limit in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                _boundary_update(np.zeros((1, 2)), np.zeros(1), limit)
        with self.assertRaisesRegex(ValueError, 'fixed19 nodes and list128'):
            RateOneBoundaryPolarCode(87, 512, 16, 512)
        code = RateOneBoundaryPolarCode(2, 8, 4, 4)
        for llr in (np.zeros(7), np.full(8, np.nan), np.full(8, np.inf)):
            with self.assertRaisesRegex(ValueError, 'finite LLR'):
                code.decode_list(llr)
        with self.assertRaises(FloatingPointError):
            _boundary_update(np.full((1, 2), 1e308), np.zeros(1), 4)


if __name__ == '__main__':
    unittest.main()
