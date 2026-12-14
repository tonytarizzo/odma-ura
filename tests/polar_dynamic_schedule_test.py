"""Bounded allocation invariants and complete physical repeated-message reconstruction."""

from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix

from baselines.polar import PolarCode
from framework.polar_count_feedback import continue_feedback
from framework.polar_dynamic_schedule import continue_dynamic, run
from framework.polar_tractable import PolarModel, PolarScenario
from tests.polar_count_cavity_test import smoke_scenario


class ScriptedBank:
    """A scheduling-only count-state fixture; physical reconstruction is tested separately."""
    change = True
    complete = True

    def __init__(self, scenario, ids):
        self.words = sorted(ids)
        self.last_raw_residual = scenario.y.copy()
        self.matrix = csc_matrix((scenario.model.n, 0))
        self.construction_seconds = 0.
        self.refits = 0

    def extend(self, ids):
        fresh = sorted(set(ids) - set(self.words))
        self.words = sorted(set(self.words).union(ids))
        return fresh, 0.

    def refit(self, initial, max_moves):
        self.refits += 1
        action = initial.copy()
        if self.refits > 1 and self.change:
            action[0] = 1
            self.last_raw_residual = np.array([0., 0., 1., 1., 2., 2., 9., 9.])
        return action, dict(converged=self.complete, moves=[], seconds=0.)


class ScriptedMemo:
    def __init__(self, code, enabled):
        self.code, self.calls, self.hits = code, 0, 0
        self.decode_seconds = self.last_scl_seconds = 0.
        self.last_hit = False

    def decode_list(self, llr):
        self.calls += 1
        return (np.zeros((1, 1), dtype=np.uint8), np.zeros(1)) if self.calls == 1 else (np.empty((0, 1)), np.empty(0))

    def stats(self):
        return dict(actual_scl_calls=self.calls, cache_hits=0, cache_bytes=0)


class DynamicScheduleTest(unittest.TestCase):
    def scripted(self, change=True, complete=True, ties=False):
        model = PolarModel(PolarCode(1, 2, 0), np.arange(8).reshape(4, 2), np.full((4, 2), 1 / np.sqrt(2)), 8)
        residual = np.ones(8) if ties else np.array([5., 5., 4., 4., 3., 3., 2., 2.])
        scenario = PolarScenario(model, residual, 1, .2)
        with patch.object(ScriptedBank, 'change', change), patch.object(ScriptedBank, 'complete', complete):
            with patch('framework.polar_dynamic_schedule.CountBank', ScriptedBank):
                with patch('framework.polar_dynamic_schedule.PayloadMemo', ScriptedMemo):
                    return continue_dynamic(scenario, Counter(), set())

    def test_actual_count_change_reorders_next_choice_without_revisiting_or_extra_budget(self):
        action, bank, meta = self.scripted()
        self.assertEqual(action, Counter({0: 1}))
        self.assertEqual(bank, {0})
        self.assertEqual([q['pattern'] for q in meta['queries']], [0, 3, 2, 1, 3, 2, 1, 0])
        self.assertEqual([r['query'] for r in meta['rankings']], [0, 1, 4])
        self.assertEqual([r['reason'] for r in meta['rankings']], ['block_start', 'action_change', 'block_start'])
        self.assertEqual(meta['stop'], 'full_sweep_no_new_ids')
        for sweep in meta['sweeps']:
            self.assertEqual(len(sweep['ranked_patterns']), len(set(sweep['ranked_patterns'])))
            self.assertLessEqual(sweep['queries'], meta['query_budget_per_sweep'])
        self.assertEqual(len(meta['queries']), meta['actual_scl_calls'] + meta['cache_hits'])

    def test_bank_growth_without_count_change_does_not_refresh_or_reset_visited(self):
        action, _, meta = self.scripted(change=False)
        self.assertFalse(action)
        self.assertEqual([q['pattern'] for q in meta['queries']], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual([r['query'] for r in meta['rankings']], [0, 4])
        self.assertEqual(meta['stop'], 'full_sweep_no_new_ids')

    def test_initial_count_cap_failure_prevents_queries(self):
        _, _, meta = self.scripted(complete=False)
        self.assertFalse(meta['complete'])
        self.assertEqual(meta['queries'], [])
        self.assertEqual(meta['rankings'], [])
        self.assertEqual(meta['stop'], 'initial_move_cap')

    def test_exact_score_ties_keep_pattern_index_order(self):
        _, _, meta = self.scripted(change=False, ties=True)
        self.assertEqual([q['pattern'] for q in meta['queries']], [0, 1, 2, 3, 0, 1, 2, 3])

    def test_real_static_equivalence_when_action_is_fixed_including_ties_and_query_cache(self):
        scenario, truth = smoke_scenario()
        original_action = truth.copy()
        bank = set(truth)
        old, old_bank, old_meta = continue_feedback(scenario, truth, bank)
        action, final_bank, meta = continue_dynamic(scenario, truth, bank)
        self.assertEqual(truth, original_action)
        self.assertEqual(action, old)
        self.assertEqual(final_bank, old_bank)
        keys = ('sweep', 'pattern', 'ids', 'new_ids', 'pre_action_sha256', 'llr_sha256', 'cache_hit')
        self.assertEqual([{k: q[k] for k in keys} for q in meta['queries']],
                         [{k: q[k] for k in keys} for q in old_meta['queries']])
        self.assertEqual(meta['ranking_refreshes'], len(meta['sweeps']))
        self.assertEqual(meta['actual_scl_calls'], old_meta['actual_scl_calls'])

    def test_complete_wrapper_preserves_multiplicity_and_terminal_support_only(self):
        scenario, truth = smoke_scenario()
        y = scenario.y.copy()
        counts, meta = run(scenario)
        self.assertEqual(Counter(counts), truth)
        self.assertEqual(Counter(dict(meta['cancellation_action'])), truth)
        self.assertEqual(meta['support_completion']['additions'], [])
        self.assertLessEqual(sum(counts.values()), scenario.k)
        self.assertTrue(meta['complete'])
        self.assertTrue(meta['complete_support'])
        np.testing.assert_array_equal(scenario.y, y)
        self.assertEqual(meta['continuation']['actual_scl_calls'] + meta['continuation']['cache_hits'],
                         len(meta['continuation']['queries']))


if __name__ == '__main__':
    unittest.main()
