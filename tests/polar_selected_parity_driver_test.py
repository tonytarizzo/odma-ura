"""Finite full-ID association, frozen-gate and paid-union checks for selected parity."""

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs/037_polar_tractable'))
import diagnose_selected_parity as driver


def gate_rows():
    rows = []
    for index, seed in enumerate(driver.SEEDS):
        novel = [101+index] if index < 2 else []
        observers = {name: dict(true_ids=[], false_ids=[], novel_true_ids=[], primary_plus_query_bank_miss_floor=3)
                     for name in (*driver.NAMES, 'union')}
        for name in ('parity128', 'union', 'ordinary4096'):
            observers[name].update(true_ids=novel, novel_true_ids=novel)
        observers['union'].update(novel_absent_shortened128_ids=novel,
            novel_absent_ordinary512_ids=novel, novel_absent_ordinary4096_ids=[])
        costs = {name: dict(total_seconds=1.) for name in driver.NAMES}
        costs['parity128']['total_seconds'] = 2.
        costs['ordinary512']['total_seconds'] = 2.
        costs['ordinary4096']['total_seconds'] = 5.
        costs['union'] = dict(total_seconds=3.01, extra_union_seconds=.01)
        rows.append(dict(seed=seed, frame=0, actual_calls=128, logical_queries=160, observers=observers, costs=costs,
            all_context_and_output_checks=True, all_ordinary_anchor_metrics_exact=True,
            observer_seconds=.1, maximum_direct_metric_error=0.))
    return rows


class SelectedParityDriverTest(unittest.TestCase):
    def test_all_ten_fixed_orders_and_literal_frozen_design(self):
        expected = {driver.NAMES[i:]+driver.NAMES[:i] for i in range(5)}
        expected |= {(driver.NAMES[i:]+driver.NAMES[:i])[::-1] for i in range(5)}
        self.assertEqual({driver.provider_order(i) for i in range(10)}, expected)
        self.assertEqual(driver.LIST_SIZES, (128, 128, 512, 4096, 128))
        self.assertEqual(driver.provider_order(10), driver.provider_order(0))
        design = json.loads((driver.BASE/'design.json').read_text())
        driver.check_design(design)
        for key in ('minimum_globally_distinct_new_true_IDs_absent_primary_final_bank',
                    'minimum_new_true_IDs_absent_entire_frame_ordinary512_union'):
            altered = copy.deepcopy(design)
            altered['mechanism_gates'][key] += 1
            with self.assertRaises(AssertionError):
                driver.check_design(altered)
        altered = copy.deepcopy(design)
        altered['selected_check']['input_index'] = 398
        with self.assertRaises(AssertionError):
            driver.check_design(altered)

    def test_paid_union_preserves_every_occurrence_without_mutating_sources(self):
        left = [dict(query=0, pattern=2, ids=[17, 21]), dict(query=7, pattern=3, ids=[25, 29])]
        right = [dict(query=0, pattern=2, ids=[21, 22]), dict(query=7, pattern=3, ids=[29, 30])]
        before, union = copy.deepcopy((left, right)), set()
        actual = driver.combine(left, right, union)
        self.assertEqual(actual[0], dict(query=0, pattern=2, ids=[17, 21, 22]))
        self.assertEqual(union, {17, 21, 22, 25, 29, 30})
        self.assertEqual((left, right), before)
        self.assertEqual(driver.combine([], [], union), [])
        with self.assertRaises(ValueError):
            driver.combine(left, right[::-1], set())
        with self.assertRaises(ValueError):
            driver.combine(left, right[:1], set())

    def test_capture_occurrence_reconstruction_checks_reused_bytes_and_all_full_ids(self):
        calls = [dict(call=0, llr_sha256='same', payload_ids=[3, 4],
            occurrences=[dict(query=0, pattern=2), dict(query=2, pattern=5)]),
            dict(call=1, llr_sha256='different', payload_ids=[9], occurrences=[dict(query=1, pattern=7)])]
        logical = []
        for query, call, pattern, hit in ((0, 0, 2, False), (1, 1, 7, False), (2, 0, 5, True)):
            logical.append(dict(query=query, call=call, pattern=pattern, cache_hit=hit,
                llr_sha256=calls[call]['llr_sha256'], ids=[(pattern << 87) | value for value in calls[call]['payload_ids']]))
        captured = dict(actual_calls=calls, logical_queries=logical)
        driver.verify_occurrences(captured)
        for kind in ('hit', 'missing_occurrence', 'ids', 'hash'):
            changed = copy.deepcopy(captured)
            if kind == 'hit':
                changed['logical_queries'][2]['cache_hit'] = False
            elif kind == 'missing_occurrence':
                changed['actual_calls'][0]['occurrences'].pop()
            elif kind == 'ids':
                changed['logical_queries'][2]['ids'] = changed['logical_queries'][0]['ids']
            else:
                changed['logical_queries'][2]['llr_sha256'] = 'different'
            with self.assertRaises(AssertionError):
                driver.verify_occurrences(changed)

    def test_whole_frame_controls_and_repeated_copy_bank_floor(self):
        unions = {name: set() for name in (*driver.NAMES, 'union')}
        unions.update(parity128={7, 9, 13}, union={7, 9, 13}, shortened128={7}, ordinary512={9}, ordinary4096={7, 9})
        result = driver.bank_observer([7, 7, 9, 11, 11, 11], [7], unions)
        self.assertEqual(result['union']['novel_true_ids'], [9])
        self.assertEqual(result['union']['novel_absent_shortened128_ids'], [9])
        self.assertEqual(result['union']['novel_absent_ordinary512_ids'], [])
        self.assertEqual(result['union']['novel_absent_ordinary4096_ids'], [])
        self.assertEqual(result['union']['primary_plus_query_bank_miss_floor'], 3)
        self.assertEqual(result['union']['false_ids'], [13])

    def test_cost_gate_pays_both_complete_queries_and_never_fabricates_zero_cost(self):
        rows = gate_rows()
        result = driver.summarize(rows)
        self.assertTrue(result['mechanism_passed'] and result['competitive_passed'] and result['passed'])
        self.assertAlmostEqual(result['costs']['union'], 16*3.01)
        for row in rows:
            row['costs']['parity128']['total_seconds'] = 4.01
            row['costs']['union']['total_seconds'] = 1.+4.01+.01
        self.assertFalse(driver.summarize(rows)['mechanism_passed'])
        rows = gate_rows()
        rows[0]['costs']['union']['total_seconds'] = rows[0]['costs']['parity128']['total_seconds']
        with self.assertRaisesRegex(ValueError, 'both complete queries'):
            driver.summarize(rows)
        for bad in (0., -1., np.nan, np.inf):
            rows = gate_rows()
            rows[0]['costs']['ordinary4096']['total_seconds'] = bad
            with self.assertRaisesRegex(ValueError, 'strictly positive'):
                driver.summarize(rows)

    def test_rate_counts_id_frame_pairs_while_exclusivity_requires_distinct_ids_and_frames(self):
        rows = gate_rows()
        for row in rows:
            row['observers']['ordinary4096']['novel_true_ids'] = [999]
        result = driver.summarize(rows)
        self.assertTrue(result['mechanism_passed'])
        self.assertFalse(result['competitive_passed'])
        self.assertEqual(result['competitive_rate_cross_products']['control_ID_frame_count'], 16)
        self.assertEqual(result['totals']['ordinary4096']['globally_distinct_novel_true_IDs'], [999])
        for row in rows[:2]:
            row['observers']['union']['novel_absent_ordinary4096_ids'] = row['observers']['union']['novel_true_ids']
        self.assertTrue(driver.summarize(rows)['competitive_passed'])
        rows[1]['observers']['union']['novel_absent_ordinary4096_ids'] = []
        rows[0]['observers']['union']['novel_absent_ordinary4096_ids'] = [101, 102]
        self.assertFalse(driver.summarize(rows)['competitive_passed'])
        rows[0]['observers']['union']['novel_absent_ordinary4096_ids'] = [101]
        rows[1]['observers']['union']['novel_absent_ordinary4096_ids'] = [101]
        self.assertFalse(driver.summarize(rows)['competitive_passed'])
        for row in rows:
            row['observers']['ordinary4096']['novel_true_ids'] = []
        self.assertTrue(driver.summarize(rows)['competitive_gates']['equal_or_better_discovery_per_paid_second'])

    def test_mechanism_requires_complete_panel_and_each_separate_frozen_gate(self):
        with self.assertRaisesRegex(ValueError, 'complete fixed16'):
            driver.summarize(gate_rows()[:-1])
        for kind in ('duplicate_global_id', 'one_frame', 'shortening', '512', 'incomplete', 'count'):
            rows = gate_rows()
            if kind == 'duplicate_global_id':
                rows[1]['observers']['union']['novel_true_ids'] = [101]
            elif kind == 'one_frame':
                rows[0]['observers']['union']['novel_true_ids'] = [101, 102]
                rows[1]['observers']['union']['novel_true_ids'] = []
            elif kind in ('shortening', '512'):
                field = 'shortened128' if kind == 'shortening' else 'ordinary512'
                for row in rows:
                    row['observers']['union'][f'novel_absent_{field}_ids'] = []
            elif kind == 'incomplete':
                rows[0]['all_context_and_output_checks'] = False
            else:
                rows[0]['actual_calls'] -= 1
            self.assertFalse(driver.summarize(rows)['mechanism_passed'], kind)
        rows = gate_rows()
        rows[0]['observers']['union']['novel_true_ids'] = [101, 101]
        with self.assertRaisesRegex(ValueError, 'distinct within each frame'):
            driver.summarize(rows)

    def test_five_provider_finite_pipeline_and_association_leave_shared_helpers_unchanged(self):
        llr = np.sin(np.arange(16)+.31)*3
        raw, original_names = llr.tobytes(), driver.captured_queries.NAMES
        occurrences = [dict(query=0, pattern=1), dict(query=5, pattern=3)]
        results, unions = {}, {}
        for name, factory in zip(driver.NAMES, driver.PROVIDERS, strict=True):
            kwargs = dict(check_index=8) if name == 'parity128' else {}
            code, union = factory(2, 16, 8, 1024, **kwargs), set()
            result, payloads = driver.captured_queries.query_provider(name, code, llr, occurrences, union)
            checked = driver.captured_queries.verify_output(code, llr, payloads, result)
            self.assertLess(checked['maximum_direct_metric_error'], 1e-10)
            self.assertEqual(llr.tobytes(), raw)
            self.assertEqual(len(payloads), 4)
            self.assertEqual(len(union), 8)
            results[name], unions[name] = result, union
        self.assertEqual(driver.captured_queries.NAMES, original_names)
        union = set()
        driver.combine(results['ordinary128']['associations'], results['parity128']['associations'], union)
        self.assertEqual(union, unions['ordinary128'] | unions['parity128'])


if __name__ == '__main__':
    unittest.main()
