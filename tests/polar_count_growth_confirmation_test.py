"""Finite cold-wrapper, prefix, integrity and prospective gate checks; no fresh large frames."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs/037_polar_tractable'))
import diagnose_count_growth_confirmation as driver
import framework.polar_count_feedback as feedback
import rollback_frames
import rollback_progressive
from tests.polar_count_cavity_test import smoke_scenario
from tests.polar_count_growth_driver_test import scripted_arm


def fixture(gains=(3, 1), candidate_wall=11.):
    rows = []
    for index, seed in enumerate(driver.SEEDS):
        gain = gains[index] if index < len(gains) else 0
        arms, metrics, costs = {}, {}, {}
        for name in driver.MODES:
            improvement = gain if name == 'B' else 0
            wall = candidate_wall if name == 'B' else 10.
            cont = dict(initial_refit=dict(converged=True), refits=[], complete=True, queries=[], actual_scl_calls=0,
                cache_hits=0, seconds=.1, sweeps=[], later_sweeps=0)
            arms[name] = dict(action=[(7, 90+improvement)], wall_seconds=wall,
                meta=dict(native=dict(seconds=1., calls=1), rollback_seconds=.1, continuation=cont,
                    support_completion=dict(seconds=.01), native_repetition_preparation_seconds=.01,
                    total_seconds=.5, complete=True))
            metrics[name] = dict(matched_copies=90+improvement, misses=10-improvement, false_copies=0,
                output_copies=90+improvement, multiplicity_capable_oracle_bank_miss_floor=10-improvement)
            costs[name] = wall+.5
        rows.append(dict(seed=seed, frame=0, order=list(driver.ORDERS[index % 2]), arms=arms, metrics=metrics,
            receiver_with_geometry_seconds=costs, geometry_seconds=.5, source_seconds=.01, verification_seconds=.01,
            legal_actions={name:True for name in driver.MODES}, original_inputs_unchanged={name:True for name in driver.MODES},
            checks=dict(native_aggregates=True, initialization=True, original_prefix=True, integer_bounds=True),
            exclusive_retained_true=[], exclusive_retained_false=[], source_repeated_copies=0,
            source_pattern_collision_copies=1))
    return rows


def scripted_complete_arms():
    arms = {}
    for name, enabled in zip(driver.MODES, (False, True), strict=True):
        arm = scripted_arm(enabled)
        arm['meta']['initial_refit']['objective_probe'] = 17.
        arms[name] = dict(action=arm['action'], meta=dict(continuation=arm['meta'], bank=arm['bank'],
            cancellation_action=arm['cancellation_action'], native=dict(calls=1, rounds=[1], valid_ids=[], residual_sha256='hash'),
            rollback_action=[], rollback_batches=[], base_bank=[]))
    return arms


class CountGrowthConfirmationTest(unittest.TestCase):
    def test_literal_unused_panel_contract_and_gates(self):
        design = json.loads((driver.BASE/'design.json').read_text())
        driver.check_design(design)
        self.assertEqual(driver.SEEDS, list(range(7301, 7429)))
        self.assertEqual(driver.ORDERS, (('A', 'B'), ('B', 'A')))
        for section, key, value in [('gates', 'minimum_net_missed_copies_saved_B_vs_A', 3),
                                    ('contract', 'K', 99), ('panel', 'frame', 1)]:
            bad = deepcopy(design)
            bad[section][key] = value
            with self.assertRaises(AssertionError):
                driver.check_design(bad)

    def test_missing_or_stale_preflight_stops_before_geometry(self):
        design_bytes = (driver.BASE/'design.json').read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            (base/'design.json').write_bytes(design_bytes)
            with patch.object(driver, 'BASE', base), patch.object(driver, 'geometry') as geometry:
                with self.assertRaises(FileNotFoundError):
                    driver.main(base/'missing')
                geometry.assert_not_called()
                valid = dict(passed=True, design_sha256=driver.digest(base/'design.json'),
                    source_sha256={'source':'valid'}, evidence_sha256={'audit':'valid'})
                changes = [('passed', False), ('design_sha256', 'bad'), ('source_sha256', {}), ('evidence_sha256', {})]
                for index,(key,value) in enumerate(changes):
                    checked = deepcopy(valid)
                    checked[key] = value
                    (base/'pre_main.json').write_text(json.dumps(checked))
                    with patch.object(driver, 'source_hashes', return_value=valid['source_sha256']), \
                            patch.object(driver, 'evidence_hashes', return_value=valid['evidence_sha256']):
                        with self.assertRaisesRegex(ValueError, 'independent preflight'):
                            driver.main(base/f'stale_{index}')
                    self.assertFalse((base/f'stale_{index}').exists())
                    geometry.assert_not_called()

    def test_full_prefix_metadata_and_initialization_are_separate_guards(self):
        arms = scripted_complete_arms()
        checked = driver.receiver_checks(arms, 3)
        self.assertTrue(all(checked[key] for key in ('native_aggregates', 'initialization', 'original_prefix', 'integer_bounds')))
        self.assertTrue(checked['prefix']['continued'])
        arms['B']['meta']['continuation']['initial_refit']['seconds'] += 123.
        self.assertTrue(driver.receiver_checks(arms, 3)['original_prefix'])
        arms['B']['meta']['continuation']['initial_refit']['objective_probe'] += 1.
        bad = driver.receiver_checks(arms, 3)
        self.assertFalse(bad['initialization'] or bad['original_prefix'])
        arms = scripted_complete_arms()
        arms['B']['meta']['native']['calls'] += 1
        bad = driver.receiver_checks(arms, 3)
        self.assertFalse(bad['native_aggregates'] or bad['initialization'])
        self.assertTrue(bad['original_prefix'])
        arms = scripted_complete_arms()
        arms['B']['meta']['continuation']['refits'][0]['meta']['unrecorded_extra'] = 1
        self.assertFalse(driver.receiver_checks(arms, 3)['original_prefix'])

    def test_growth_endpoint_and_bound_tampering_rejected(self):
        arms = scripted_complete_arms()
        arms['B']['meta']['continuation']['later_sweep_bound'] = 0
        self.assertFalse(driver.receiver_checks(arms, 3)['integer_bounds'])
        arms = scripted_complete_arms()
        arms['B']['meta']['continuation']['queries'][4]['pre_action_sha256'] = 'incorrect'
        self.assertFalse(driver.receiver_checks(arms, 3)['original_prefix'])

    def test_complete_wrappers_are_cold_private_and_preserve_repeated_source(self):
        scenario, truth = smoke_scenario()
        original_model, original_code = scenario.model, scenario.model.code
        before = driver.input_snapshot(scenario)
        memo_class, instances = feedback.PayloadMemo, []

        def private_memo(*args, **kwargs):
            value = memo_class(*args, **kwargs)
            instances.append(value)
            return value

        with patch.object(feedback, 'PayloadMemo', side_effect=private_memo), \
                patch.object(rollback_frames, 'native', wraps=rollback_frames.native) as native, \
                patch.object(rollback_progressive, 'progressive', wraps=rollback_progressive.progressive) as rollback:
            for order in driver.ORDERS:
                arms = {}
                for name in order:
                    action, meta = driver.run_arm(scenario, name)
                    self.assertEqual(Counter(action), truth)
                    self.assertEqual(scenario.model, original_model)
                    self.assertIs(scenario.model.code, original_code)
                    self.assertEqual(driver.input_snapshot(scenario), before)
                    self.assertTrue(meta['complete'] and meta['complete_support'])
                    self.assertTrue(driver.valid_action(scenario, sorted(action.items())))
                    self.assertTrue(meta['continuation']['memoized'])
                    self.assertEqual(meta['continuation']['count_growth'] if name == 'B'
                        else meta['continuation'].get('count_growth', False), name == 'B')
                    arms[name] = dict(action=sorted(action.items()), meta=meta)
                checked = driver.receiver_checks(arms, scenario.k)
                self.assertTrue(checked['initialization'] and checked['original_prefix'] and checked['integer_bounds'])
        self.assertEqual(native.call_count, 4)
        self.assertEqual(rollback.call_count, 4)
        self.assertEqual(len(instances), 4)
        self.assertEqual(len({id(value.cache) for value in instances}), 4)
        with self.assertRaises(ValueError):
            driver.run_arm(scenario, 'C')

    def test_capability_boundary_complete_costs_and_no_retrospective_cost_gate(self):
        checked = driver.summarize(fixture(candidate_wall=500.))
        self.assertTrue(checked['passed'])
        self.assertEqual((checked['net_misses_saved'], checked['better_frames'], checked['net_without_best_frame']), (4, 2, 1))
        self.assertEqual(checked['receiver_with_geometry_seconds'], {'A':128*10.5, 'B':128*500.5})
        self.assertEqual(checked['stage_seconds']['A']['complete_wall_seconds'], 1280.)
        self.assertEqual(checked['source_pattern_collision_copies'], 128)
        self.assertNotIn('historical_initialization', checked)
        self.assertFalse(driver.summarize(fixture((4,)))['passed'])
        self.assertFalse(driver.summarize(fixture((4, 3, -3)))['gates']['no_frame_regression_over_two'])
        self.assertFalse(driver.summarize(fixture((4, 2, -2)))['gates']['net_without_best_frame'])
        self.assertTrue(driver.summarize(fixture((4, 3, -2)))['passed'])

    def test_frozen_invariants_can_each_reject(self):
        for kind,key,gate in [('checks', 'initialization', 'initialization_and_prefix'),
                              ('checks', 'original_prefix', 'initialization_and_prefix'),
                              ('checks', 'integer_bounds', 'integer_bounds'),
                              ('original_inputs_unchanged', 'B', 'inputs_unchanged'),
                              ('legal_actions', 'B', 'all_output_counts_legal')]:
            rows = fixture()
            rows[0][kind][key] = False
            result = driver.summarize(rows)
            self.assertFalse(result['gates'][gate] or result['passed'])
        rows = fixture()
        rows[0]['arms']['B']['meta']['continuation']['initial_refit']['converged'] = False
        self.assertFalse(driver.summarize(rows)['gates']['all_refits_converged'])
        rows = fixture()
        rows[0]['arms']['B']['meta']['complete'] = False
        self.assertFalse(driver.summarize(rows)['gates']['all128_complete'])

    def test_partial_reordered_corrupt_counters_and_costs_rejected(self):
        for rows in (fixture()[:-1], list(reversed(fixture()))):
            with self.assertRaises(ValueError):
                driver.summarize(rows)
        rows = fixture()
        rows[0]['order'].reverse()
        with self.assertRaisesRegex(ValueError, 'alternating'):
            driver.summarize(rows)
        rows = fixture()
        rows[0]['arms']['B']['meta']['continuation']['actual_scl_calls'] = 1
        with self.assertRaisesRegex(ValueError, 'counters'):
            driver.summarize(rows)
        rows = fixture()
        rows[0]['receiver_with_geometry_seconds']['B'] += .1
        with self.assertRaises(AssertionError):
            driver.summarize(rows)
        rows = fixture()
        rows[0]['arms']['B']['wall_seconds'] = float('nan')
        with self.assertRaises(ValueError):
            driver.summarize(rows)


if __name__ == '__main__':
    unittest.main()
