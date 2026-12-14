"""Affine-tail scores and global decisions checked against full original codewords."""

from itertools import product
import math
import unittest

import numpy as np

from baselines.polar import PolarCode
from framework.polar_crc_tail import TailProposer, _integer, _top_indices, ordinary_checkpoint


class PolarCRCTailTest(unittest.TestCase):
    def test_ordinary_checkpoint_does_not_change_any_list_or_metric(self):
        for size in (1, 2, 4, 8, 128):
            code = PolarCode(3, 16, 4, size)
            for values in product((-2., 0., 2.), repeat=4):
                llr = np.zeros(16); llr[[0, 3, 8, 15]] = values
                ordinary, old_metrics = code.decode_list(llr)
                payloads, metrics, state = ordinary_checkpoint(code, llr, 8, 8)
                np.testing.assert_array_equal(payloads, ordinary)
                np.testing.assert_array_equal(metrics, old_metrics)
                self.assertEqual(state["prefixes"].shape, (min(2, size), 1))

    def test_all_small_affine_scores_and_global_top4_match_exhaustive_full_likelihoods(self):
        llr = np.sin(np.arange(16) + .37) + .17 * np.cos(np.arange(16) * 1.31)
        for bits in (3, 6):
            code = PolarCode(bits, 16, 4, 1 << (bits + 4))
            proposer = TailProposer(code, 8)
            result = proposer.query(llr)
            payloads = np.array(list(product((0, 1), repeat=bits)), dtype=np.uint8)
            expected = np.logaddexp(0., -(1. - 2. * code.encode(payloads)) * llr).sum(axis=1)
            indexed = dict(zip(map(_integer, payloads), expected, strict=True))
            seen = set()
            for row, prefix in enumerate(proposer._prefix_integers):
                for suffix, metric in enumerate(proposer._scores[row]):
                    word = (prefix << proposer.dimension) | suffix
                    self.assertAlmostEqual(metric, indexed[word], places=12)
                    seen.add(word)
            self.assertEqual(seen, set(indexed))
            best = sorted(indexed, key=lambda word: (indexed[word], word))[:4]
            self.assertEqual(list(map(_integer, result["payloads"])), best)
            for rank, word in enumerate(sorted(indexed, key=lambda value: (indexed[value], value)), start=1):
                report = proposer.rank(payloads[word])
                self.assertEqual(report["rank"], rank)
                self.assertAlmostEqual(report["metric"], indexed[word], places=12)

    def test_zero_ties_use_full_payload_order_across_differently_ordered_parents(self):
        scores, prefixes = np.zeros((3, 4)), [7, 1, 4]
        indices = _top_indices(scores, prefixes, 2, 5)
        self.assertEqual(indices.tolist(), [4, 5, 6, 7, 8])
        code = PolarCode(6, 16, 4, 1024)
        proposer = TailProposer(code, 8)
        result = proposer.query(np.zeros(16))
        self.assertEqual(list(map(_integer, result["payloads"])), [0, 1, 2, 3])
        self.assertEqual(result["meta"]["fourth_fifth_gap"], 0.)
        for word in (0, 3, 4, 63):
            bits = np.array([(word >> index) & 1 for index in range(5, -1, -1)], dtype=np.uint8)
            self.assertEqual(proposer.rank(bits)["rank"], word + 1)

    def test_absent_prefix_and_observer_do_not_change_selected_outputs(self):
        proposer = TailProposer(PolarCode(6, 16, 4, 1), 8)
        with self.assertRaisesRegex(ValueError, "Run a query"):
            proposer.rank(np.zeros(6))
        result = proposer.query(np.linspace(-.9, 1.3, 16))
        output = result["payloads"].copy()
        absent = np.zeros(6, dtype=np.uint8)
        absent[:proposer.prefix_bits] = proposer._prefixes[0]
        absent[0] ^= 1
        self.assertEqual(proposer.rank(absent), {"prefix_retained": False, "rank": None, "metric": None})
        proposer.rank(output[0])
        np.testing.assert_array_equal(result["payloads"], output)
        for invalid in (np.zeros(15), np.full(16, np.nan)):
            with self.assertRaisesRegex(ValueError, "finite LLR"):
                proposer.query(invalid)

    def test_actual87_bit_metrics_and_affine_maps_match_complete_original_encoding(self):
        code = PolarCode(87, 512, 16, 128)
        proposer = TailProposer(code)
        self.assertEqual((proposer.prefix_bits, proposer.dimension, proposer.start), (72, 15, 480))
        llr = .73 * np.sin(np.arange(512) * .61) + .41 * np.cos(np.arange(512) * .17) + .013 * np.arange(512) / 512
        before = llr.copy()
        result = proposer.query(llr)
        self.assertEqual(result["payloads"].shape, (4, 87))
        ordinary, metrics = code.decode_list(llr)
        np.testing.assert_array_equal(result["ordinary_payloads"], ordinary)
        np.testing.assert_array_equal(result["ordinary_metrics"], metrics)
        for row, suffix in ((0, 0), (1, 1), (17, 1234), (127, 32767)):
            tail = np.array([(suffix >> index) & 1 for index in range(14, -1, -1)], dtype=np.uint8)
            payload = np.concatenate((proposer._prefixes[row], tail))
            direct = np.logaddexp(0., -(1. - 2. * code.encode(payload)) * llr).sum()
            self.assertLessEqual(abs(direct - proposer._scores[row, suffix]), 5e-12 * (1 + abs(direct)))
        self.assertEqual(result["meta"]["complete_tail_scores"], 128 * 32768)
        self.assertEqual(result["meta"]["fwht_additions_subtractions"], 128 * 32768 * 15)
        np.testing.assert_array_equal(llr, before)

    def test_rate_one_global_ml_is_not_general_exact_marginal_scl(self):
        a, b = 1 / (1 + math.exp(-1)), 1 / (1 + math.exp(-5))
        parent_weight = {"A": 1., "B": .36}
        probabilities = {"A": a, "B": b}
        parity = [(parent_weight[name] * probability, name, bit) for name, p in probabilities.items()
                  for bit, probability in enumerate((p*p + (1-p)*(1-p), 2*p*(1-p)))]
        kept = sorted(parity, reverse=True)[:2]
        self.assertEqual({name for _, name, _ in kept}, {"A"})
        complete = [(parent_weight[name] * (p if first == 0 else 1-p) * (p if second == 0 else 1-p), name, first, second)
                    for name, p in probabilities.items() for first, second in product((0, 1), repeat=2)]
        self.assertEqual([(name, first, second) for _, name, first, second in sorted(complete, reverse=True)[:2]],
                         [("A", 0, 0), ("B", 0, 0)])


if __name__ == "__main__":
    unittest.main()
