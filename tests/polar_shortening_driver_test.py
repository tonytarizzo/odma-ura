"""Finite reconstruction, occurrence association and literal shortening gate checks."""

from collections import Counter
import copy
import hashlib
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs/037_polar_tractable'))
import diagnose_shortening as driver
from framework.polar_count_feedback import continue_feedback
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_shortened_scl import ShortenedPolarCode
from tests.polar_count_cavity_test import smoke_scenario


class ShorteningDriverTest(unittest.TestCase):
    def test_actual_count_trajectory_reconstructs_bytes_without_decoding_or_refitting(self):
        scenario, truth = smoke_scenario()
        instances = []

        class Recorded(driver.PolarCode):
            def __init__(self, *args):
                super().__init__(*args)
                self.trace = []
                instances.append(self)

            def decode_list(self, llr):
                payloads, metrics = super().decode_list(llr)
                self.trace.append(dict(query=len(self.trace), llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),
                    payload_ids=[driver.integer(row) for row in payloads], metrics=metrics.tolist(), raw=llr.tobytes()))
                return payloads, metrics

        action, bank, continuation = continue_feedback(scenario, Counter(), [], code_factory=Recorded)
        before = driver.input_snapshot(scenario)
        meta = dict(rollback_action=[], base_bank=[], bank=sorted(bank), continuation=continuation,
                    cancellation_action=driver.normalized(sorted(action.items())))
        trace = instances[0].trace
        expected = [row['raw'] for row in trace]
        anchors = [{key: value for key, value in row.items() if key != 'raw'} for row in trace]
        llrs, captured = driver.reconstruct(scenario, meta, anchors, copy.deepcopy(anchors))
        self.assertEqual([row.tobytes() for row in llrs], expected)
        self.assertEqual(before, driver.input_snapshot(scenario))
        self.assertEqual(len(captured['logical_queries']), len(continuation['queries']))
        self.assertEqual(sum(len(row['occurrences']) for row in captured['actual_calls']), len(continuation['queries']))
        self.assertTrue(captured['complete_chronology_verified'])
        self.assertTrue(continuation['refits'])
        self.assertTrue(any(row['meta']['moves'] for row in continuation['refits']))
        self.assertGreater(sum(truth.values()), len(truth))
        bad = copy.deepcopy(meta)
        bad['continuation']['queries'][0]['llr_sha256'] = '0'*64
        with self.assertRaises(AssertionError):
            driver.reconstruct(scenario, bad, anchors, anchors)
        bad = copy.deepcopy(meta)
        bad['continuation']['queries'][0]['pre_action_sha256'] = '0'*64
        with self.assertRaises(AssertionError):
            driver.reconstruct(scenario, bad, anchors, anchors)

    def test_count_move_replay_preserves_copies_and_checks_recorded_outside_count(self):
        initial = Counter({7: 2, 9: 1})
        moves = [dict(kind='swap', old=7, new=8, outside_count=1),
                 dict(kind='drop', old=9, new=None, outside_count=2),
                 dict(kind='add', old=None, new=8, outside_count=1)]
        self.assertEqual(driver.apply_moves(initial, moves, 4), Counter({8: 2, 7: 1}))
        self.assertEqual(initial, Counter({7: 2, 9: 1}))
        bad = copy.deepcopy(moves)
        bad[1]['old'] = 99
        with self.assertRaises(AssertionError):
            driver.apply_moves(initial, bad, 4)

    def test_all_occurrences_retain_pattern_association_and_empty_outputs(self):
        occurrences = [dict(query=0, pattern=2), dict(query=4, pattern=3), dict(query=9, pattern=2)]
        self.assertEqual(driver.associate_payloads([1, 5], occurrences, 3),
            [dict(query=0, pattern=2, ids=[17, 21]), dict(query=4, pattern=3, ids=[25, 29]),
             dict(query=9, pattern=2, ids=[17, 21])])
        self.assertEqual(driver.associate_payloads([], occurrences, 3),
            [dict(query=row['query'], pattern=row['pattern'], ids=[]) for row in occurrences])

    def test_erasure_restoration_and_shortening_metrics_with_immutable_input(self):
        llr = np.array([np.cos(j+.4) for j in range(16)])
        llr[0] = -13.
        before = llr.copy()
        occurrences = [dict(query=0, pattern=1), dict(query=8, pattern=2)]
        for name, provider in (('erasure128', RepetitionPolarCode), ('shortened128', ShortenedPolarCode)):
            code, union = provider(2, 16, 8, 1024), set()
            started = time.perf_counter()
            result, payloads = driver.query_provider(name, code, llr, occurrences, union)
            wall_seconds = time.perf_counter()-started
            self.assertLessEqual(result['decode_seconds']+result['association_seconds'], wall_seconds)
            checked = driver.verify_output(code, llr, payloads, result)
            self.assertLess(checked['maximum_direct_metric_error'], 1e-10)
            self.assertEqual(len(payloads), 4)
            self.assertEqual(union, {word for row in result['associations'] for word in row['ids']})
            self.assertEqual(len(union), 8)
            self.assertGreater(result['decode_seconds'], 0.)
            self.assertGreater(result['association_seconds'], 0.)
            np.testing.assert_array_equal(llr, before)

    def test_ten_orders_balance_every_provider_position(self):
        orders = [driver.provider_order(index) for index in range(10)]
        self.assertEqual(len(set(orders)), 10)
        for name in driver.NAMES:
            self.assertEqual(Counter(order.index(name) for order in orders), Counter({j: 2 for j in range(5)}))

    def test_empty_valid_list_has_empty_metric_audit_without_empty_encode(self):
        class EmptyCode:
            n, payload_bits = 16, 2

            def encode(self, payloads):
                raise AssertionError('Empty candidate lists must not enter the polar reshape')

        result = dict(payload_ids=[], metrics=[])
        checked = driver.verify_output(EmptyCode(), np.zeros(16), np.empty((0, 2), dtype=np.uint8), result, result)
        self.assertEqual(checked, dict(maximum_direct_metric_error=0., maximum_anchor_metric_error=0.))

    def test_whole_frame_novelty_deduplicates_truth_and_retains_repeat_count_floor(self):
        unions = {name: set() for name in driver.NAMES}
        unions['shortened128'] = {11, 12, 90}
        unions['erasure128'] = {11}
        unions['ordinary512'] = {11, 12}
        observed = driver.bank_observer([10, 11, 11, 12], {10}, unions)
        self.assertEqual(observed['shortened128']['novel_true_ids'], [11, 12])
        self.assertEqual(observed['shortened128']['novel_absent_erasure_ids'], [12])
        self.assertEqual(observed['shortened128']['novel_absent_ordinary512_ids'], [])
        self.assertEqual(observed['shortened128']['false_ids'], [90])
        self.assertEqual(observed['shortened128']['primary_plus_query_bank_miss_floor'], 0)
        self.assertEqual(observed['erasure128']['primary_plus_query_bank_miss_floor'], 1)

    def test_prospective_gates_require_distinct_ids_frames_erasure_exclusion_and_cost(self):
        rows = []
        for seed in driver.SEEDS:
            observer = driver.bank_observer([], [], {name: set() for name in driver.NAMES})
            rows.append(dict(seed=seed, frame=0, actual_calls=128, logical_queries=200,
                costs={name: dict(total_seconds=1.) for name in driver.NAMES}, observers=observer,
                all_occurrences_associated=True, all_original_anchors_verified=True,
                all_outputs_legal_and_metrics_restored=True, original_inputs_unchanged=True, observer_seconds=.1,
                maximum_direct_metric_error=0., maximum_anchor_metric_error=0.))
        for row, word in zip(rows[:2], (11, 12)):
            row['observers']['shortened128']['novel_true_ids'] = [word]
            row['observers']['shortened128']['novel_absent_erasure_ids'] = [word]
        self.assertTrue(driver.summarize(rows)['passed'])
        with self.assertRaisesRegex(ValueError, 'complete fixed16'):
            driver.summarize(rows[:-1])
        bad = copy.deepcopy(rows)
        bad[1]['observers']['shortened128']['novel_true_ids'] = [11]
        self.assertFalse(driver.summarize(bad)['gates']['two_globally_distinct_new_true_IDs'])
        bad = copy.deepcopy(rows)
        for row in bad:
            row['observers']['shortened128']['novel_absent_erasure_ids'] = []
        self.assertFalse(driver.summarize(bad)['passed'])
        bad = copy.deepcopy(rows)
        for row in bad:
            row['costs']['shortened128']['total_seconds'] = 2.01
        self.assertFalse(driver.summarize(bad)['passed'])
        bad = copy.deepcopy(rows)
        bad[0]['all_original_anchors_verified'] = False
        self.assertFalse(driver.summarize(bad)['passed'])


if __name__ == '__main__':
    unittest.main()
