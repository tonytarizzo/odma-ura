"""Finite full-ID association, paid union and prospective boundary-gate checks."""

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs/037_polar_tractable'))
import diagnose_rate_one_boundary as driver


def gate_rows():
    rows = []
    for index, seed in enumerate(driver.SEEDS):
        novel = [101+index] if index < 2 else []
        observers = {name: dict(true_ids=[], false_ids=[], novel_true_ids=[], primary_plus_query_bank_miss_floor=3)
                     for name in (*driver.NAMES, 'union')}
        for name in ('boundary128', 'union', 'ordinary512'):
            observers[name].update(true_ids=novel, novel_true_ids=novel)
        observers['union'].update(novel_absent_maxlog128_ids=novel, novel_absent_ordinary512_ids=[])
        costs = {name: dict(total_seconds=1.) for name in driver.NAMES}
        costs['ordinary512']['total_seconds'] = 4.
        costs['union'] = dict(total_seconds=2.01)
        rows.append(dict(seed=seed, frame=0, actual_calls=128, logical_queries=160, observers=observers, costs=costs,
                         all_context_and_output_checks=True, observer_seconds=.1, maximum_direct_metric_error=0.))
    return rows


class BoundaryDriverTest(unittest.TestCase):
    def test_paid_union_preserves_every_full_pattern_occurrence_and_empty_support(self):
        left = [dict(query=0, pattern=2, ids=[17, 21]), dict(query=7, pattern=3, ids=[25, 29])]
        right = [dict(query=0, pattern=2, ids=[21, 22]), dict(query=7, pattern=3, ids=[29, 30])]
        before, union = copy.deepcopy((left, right)), set()
        result = driver.combine(left, right, union)
        self.assertEqual(union, {17, 21, 22, 25, 29, 30})
        self.assertEqual(result[0], dict(query=0, pattern=2, ids=[17, 21, 22]))
        self.assertEqual((left, right), before)
        self.assertEqual(driver.combine([], [], union), [])
        with self.assertRaises(ValueError):
            driver.combine(left, right[::-1], set())
        with self.assertRaises(ValueError):
            driver.combine(left, right[:1], set())

    def test_whole_frame_exclusion_and_multiplicity_floor(self):
        unions = {name: set() for name in (*driver.NAMES, 'union')}
        unions.update(boundary128={7, 9, 13}, union={7, 9, 13}, ordinary512={9}, maxlog128={7})
        result = driver.bank_observer([7, 7, 9, 11, 11, 11], [7], unions)
        self.assertEqual(result['union']['novel_true_ids'], [9])
        self.assertEqual(result['union']['novel_absent_ordinary512_ids'], [])
        self.assertEqual(result['union']['novel_absent_maxlog128_ids'], [9])
        self.assertEqual(result['union']['primary_plus_query_bank_miss_floor'], 3)
        self.assertEqual(result['union']['false_ids'], [13])

    def test_prospective_rate_gate_charges_both_queries_and_union(self):
        rows = gate_rows()
        result = driver.summarize(rows)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['costs']['union'], 16*2.01)
        for row in rows:
            row['costs']['union']['total_seconds'] = 4.001
        result = driver.summarize(rows)
        self.assertFalse(result['mechanism_passed'])
        self.assertFalse(result['competitive_passed'])
        with self.assertRaises(ValueError):
            driver.summarize(rows[:-1])

    def test_more_control_discoveries_need_either_cost_rate_or_repeated_exclusivity(self):
        rows = gate_rows()
        rows[0]['observers']['ordinary512']['novel_true_ids'] = [101, 301, 302, 303]
        result = driver.summarize(rows)
        self.assertTrue(result['mechanism_passed'])
        self.assertFalse(result['competitive_passed'])
        for row in rows[:2]:
            row['observers']['union']['novel_absent_ordinary512_ids'] = row['observers']['union']['novel_true_ids']
        self.assertTrue(driver.summarize(rows)['competitive_passed'])
        rows[1]['observers']['union']['novel_absent_ordinary512_ids'] = []
        rows[0]['observers']['union']['novel_absent_ordinary512_ids'] = [101, 102]
        self.assertFalse(driver.summarize(rows)['competitive_passed'])
        for row in rows:
            row['observers']['ordinary512']['novel_true_ids'] = []
        self.assertTrue(driver.summarize(rows)['competitive_gates']['equal_or_better_discovery_per_paid_second'])

    def test_repeated_ids_or_one_frame_do_not_pass_discovery(self):
        rows = gate_rows()
        rows[1]['observers']['union']['novel_true_ids'] = [101]
        self.assertFalse(driver.summarize(rows)['mechanism_passed'])
        rows = gate_rows()
        rows[0]['observers']['union']['novel_true_ids'] = [101, 102]
        rows[1]['observers']['union']['novel_true_ids'] = []
        self.assertFalse(driver.summarize(rows)['mechanism_passed'])
        rows = gate_rows()
        rows[0]['all_context_and_output_checks'] = False
        self.assertFalse(driver.summarize(rows)['mechanism_passed'])

    def test_all_fixed_providers_return_original_metrics_and_associations_on_finite_input(self):
        llr = np.sin(np.arange(16)+.31)*3
        raw = llr.tobytes()
        occurrences = [dict(query=0, pattern=1), dict(query=5, pattern=3)]
        results, unions = {}, {}
        for name, factory in zip(driver.NAMES, driver.PROVIDERS, strict=True):
            code, union = factory(2, 16, 8, 1024), set()
            result, payloads = driver.captured_queries.query_provider(name, code, llr, occurrences, union)
            checked = driver.captured_queries.verify_output(code, llr, payloads, result)
            self.assertLess(checked['maximum_direct_metric_error'], 1e-10)
            self.assertEqual(llr.tobytes(), raw)
            self.assertEqual(len(payloads), 4)
            self.assertEqual(len(union), 8)
            results[name], unions[name] = result, union
        union = set()
        driver.combine(results['repetition128']['associations'], results['boundary128']['associations'], union)
        self.assertEqual(union, unions['repetition128'] | unions['boundary128'])
        self.assertEqual({driver.provider_order(i) for i in range(8)},
                         {driver.NAMES[i:]+driver.NAMES[:i] for i in range(4)} |
                         {(driver.NAMES[i:]+driver.NAMES[:i])[::-1] for i in range(4)})


if __name__ == '__main__':
    unittest.main()
