"""Complete finite all-stage replay and prospective gate logic; no fresh panel generation."""

from collections import Counter
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs/037_polar_tractable'))
import diagnose_all_stage_repetition as driver
from tests.polar_count_cavity_test import smoke_scenario


class AllStageReceiverTest(unittest.TestCase):
    def test_actual_repeated_receiver_and_full_recorded_replays(self):
        scenario, truth = smoke_scenario()
        before = driver.input_snapshot(scenario)
        model, code = scenario.model, scenario.model.code
        arms = {}
        for name, run in (('reference', driver.reference), ('candidate', driver.candidate)):
            counts, meta = run(scenario)
            self.assertEqual(Counter(counts), truth)
            arms[name] = dict(action=sorted(counts.items()), meta=meta)
        audit = driver.compare_receivers(scenario, arms)
        self.assertTrue(all(audit['checks'].values()))
        self.assertEqual(audit['stages']['rollback']['queries_reference'], 32)
        self.assertEqual(audit['stages']['rollback']['queries_candidate'], 32)
        for name in driver.NAMES:
            recorded = audit['arms'][name]
            self.assertEqual(recorded['action'], arms[name]['action'])
            self.assertEqual(len(recorded['stage_queries']['continuation']),
                             arms[name]['meta']['continuation']['actual_scl_calls'])
        self.assertIs(scenario.model, model)
        self.assertIs(scenario.model.code, code)
        self.assertEqual(before, driver.input_snapshot(scenario))

    def test_direct_input_bytes_order_and_metrics_cannot_be_hidden(self):
        llr = np.array([.1, .2], dtype=np.float64)
        words = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        metrics = np.array([1., 1.])
        left = [(llr.tobytes(), words, metrics)]
        self.assertTrue(driver.compare_traces(left, left)['same_ordered_payloads'])
        altered = llr.copy()
        altered[0] = np.nextafter(altered[0], np.inf)
        result = driver.compare_traces(left, [(altered.tobytes(), words, metrics)])
        self.assertFalse(result['same_llr_bytes'])
        self.assertFalse(result['metrics_within_tolerance'])
        result = driver.compare_traces(left, [(llr.tobytes(), words[::-1], metrics)])
        self.assertFalse(result['same_ordered_payloads'])
        result = driver.compare_traces(left, [(llr.tobytes(), words, metrics+1e-6)])
        self.assertFalse(result['metrics_within_tolerance'])
        self.assertFalse(driver.compare_traces(left, [])['same_query_count'])

    def test_frozen_aggregate_gates_require_full_panel_every_signature_and_fit(self):
        fit = {'converged': True}
        values = dict(matched_copies=100, misses=0, false_copies=0, output_copies=100,
                      multiplicity_capable_oracle_bank_miss_floor=0)
        stage = dict(queries_reference=1, queries_candidate=1)
        rows = []
        for seed in driver.SEEDS:
            rows.append(dict(seed=seed, frame=0, receiver_with_geometry_seconds={'reference': 1., 'candidate': .96},
                metrics={name: values.copy() for name in driver.NAMES},
                arms={name: dict(meta=dict(complete=True, continuation=dict(initial_refit=fit.copy(), refits=[])))
                      for name in driver.NAMES}, identical_receiver_semantics=True,
                original_inputs_unchanged={name: True for name in driver.NAMES},
                replay=dict(arms={name: dict(seconds=.1) for name in driver.NAMES},
                    comparison_serialization_seconds=.01, maximum_metric_error=0.,
                    checks=dict(all_replay_actions_match_timed=True, all_replay_semantics_match_timed=True,
                        replay_callers_unchanged=True, all_actual_inputs_and_ordered_lists_identical=True),
                    stages={name: stage.copy() for name in driver.STAGES})))
        self.assertTrue(driver.summarize(rows)['passed'])
        with self.assertRaisesRegex(ValueError, 'complete fixed16'):
            driver.summarize(rows[:-1])
        bad = copy.deepcopy(rows)
        bad[0]['replay']['checks']['all_replay_semantics_match_timed'] = False
        self.assertFalse(driver.summarize(bad)['passed'])
        bad = copy.deepcopy(rows)
        bad[0]['arms']['candidate']['meta']['continuation']['initial_refit']['converged'] = False
        self.assertFalse(driver.summarize(bad)['passed'])
        bad = copy.deepcopy(rows)
        for row in bad[:5]:
            row['receiver_with_geometry_seconds']['candidate'] = 1.01
        for row in bad[5:]:
            row['receiver_with_geometry_seconds']['candidate'] = .8
        result = driver.summarize(bad)
        self.assertTrue(result['gates']['three_percent_complete_receiver_saving'])
        self.assertFalse(result['gates']['candidate_faster_at_least12_frames'])


if __name__ == '__main__':
    unittest.main()
