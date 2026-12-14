"""Prospective gates reject incomplete panels, reused IDs and single-frame concentration."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

JOB = Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'
sys.path.insert(0, str(JOB))
SPEC = importlib.util.spec_from_file_location('dynamic_driver', JOB / 'diagnose_dynamic_schedule.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def fixture():
    rows = []
    for seed in DRIVER.SEEDS:
        arm = dict(metrics=dict(misses=1, false_copies=0, output_copies=99, bank_misses=1), wall_seconds=.1,
            meta=dict(complete=True, initial_refit=dict(converged=True), refits=[], queries=[],
                actual_scl_calls=0, cache_hits=0, ranking_seconds=.01))
        rows.append(dict(seed=seed, arms={name:deepcopy(arm) for name in DRIVER.MODES},
            exclusive_retained=[], geometry_seconds=.2, paid_initialization_seconds=1.))
    for i in (0, 1):
        rows[i]['arms']['dynamic']['metrics'].update(misses=0, output_copies=100, bank_misses=0)
        rows[i]['exclusive_retained'] = [1000+i]
    return rows


class DynamicDriverTest(unittest.TestCase):
    def test_live_tuple_counts_match_saved_JSON_but_changed_candidate_list_does_not(self):
        query = dict(query=0,sweep=0,pattern=0,list_size=128,context='raw',restored=[],outside_count=98,
            pending=98,variance=.1,pre_action_sha256='action',llr_sha256='llr',ids=[7],new_ids=[],refit_index=None)
        meta = dict(initial_refit_action=[(7,2)],complete=True,stop='full_sweep_no_new_ids',
            sweep_cap_with_new_ids=False,sweeps=[],initial_refit=dict(moves=[]),queries=[query],refits=[])
        arm = dict(cancellation_action=[(7,2)],bank=[7],meta=meta)
        saved = dict(seed=6501,arms=dict(raw128=json.loads(json.dumps(dict(action=arm['cancellation_action'],bank=[7],meta=meta)))))
        DRIVER.verify_static(arm,saved)
        saved['arms']['raw128']['meta']['queries'][0]['ids']=[8]
        with self.assertRaises(AssertionError):
            DRIVER.verify_static(arm,saved)

    def test_exact_gate_boundary_and_explicit_mixed_time_costs(self):
        result = DRIVER.summarize(fixture())
        self.assertTrue(result['advance'])
        self.assertEqual(result['net_misses_saved'], 2)
        self.assertEqual(result['net_without_best_frame'], 1)
        self.assertEqual(len(result['exclusive_retained']), 2)
        self.assertEqual(len(result['exclusive_frames']), 2)
        for name in DRIVER.MODES:
            self.assertAlmostEqual(result['new_continuation_wall_seconds'][name], 6.4)
            self.assertAlmostEqual(result['mixed_time_standalone_estimate'][name], 83.2)
        all_better = fixture()
        for row in all_better:
            row['arms']['dynamic']['metrics']['misses'] = 0
        self.assertEqual(DRIVER.summarize(all_better)['maximum_frame_regression'], 0)

    def test_distinct_IDs_and_multiple_frames_are_separate_requirements(self):
        rows = fixture()
        rows[1]['exclusive_retained'] = rows[0]['exclusive_retained']
        result = DRIVER.summarize(rows)
        self.assertFalse(result['gates']['exclusive_IDs'])
        self.assertTrue(result['gates']['exclusive_frames'])
        rows = fixture()
        rows[0]['exclusive_retained'] += rows[1]['exclusive_retained']
        rows[1]['exclusive_retained'] = []
        result = DRIVER.summarize(rows)
        self.assertTrue(result['gates']['exclusive_IDs'])
        self.assertFalse(result['gates']['exclusive_frames'])

    def test_single_frame_net_gain_and_incomplete_count_fit_do_not_advance(self):
        rows = fixture()
        rows[0]['arms']['static']['metrics']['misses'] = 2
        rows[1]['arms']['dynamic']['metrics']['misses'] = 1
        result = DRIVER.summarize(rows)
        self.assertTrue(result['gates']['net_miss_gain'])
        self.assertFalse(result['gates']['net_without_best_frame'])
        rows = fixture()
        rows[0]['arms']['dynamic']['meta']['initial_refit']['converged'] = False
        self.assertFalse(DRIVER.summarize(rows)['gates']['all_fits_converged'])
        rows = fixture()
        rows[0]['arms']['dynamic']['metrics']['output_copies'] = 101
        self.assertFalse(DRIVER.summarize(rows)['gates']['count_caps'])

    def test_missing_duplicate_and_inconsistent_counter_records_are_rejected(self):
        with self.assertRaises(ValueError):
            DRIVER.summarize(fixture()[:-1])
        rows = fixture()
        rows[-1]['seed'] = rows[0]['seed']
        with self.assertRaises(ValueError):
            DRIVER.summarize(rows)
        rows = fixture()
        rows[0]['arms']['dynamic']['meta']['actual_scl_calls'] = 1
        with self.assertRaisesRegex(ValueError, 'counters'):
            DRIVER.summarize(rows)


if __name__ == '__main__':
    unittest.main()
