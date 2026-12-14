"""Terminal-window identity, independent-bank reconciliation and the deterministic prefix obstruction."""

from collections import Counter
import copy
import unittest
from unittest.mock import patch

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_persistent_count import branch as old_branch
from framework.polar_terminal_rescue import MODES, rescue, terminal_window
from framework.polar_tractable import PolarModel, PolarScenario


def fixture():
    positions = np.tile(np.array([np.arange(8), np.arange(4, 12)]), (64, 1))
    model = PolarModel(PolarCode(3, 8, 4, 128), positions, np.full((128, 8), 1/np.sqrt(8)), 12)
    scenario = PolarScenario(model, np.zeros(12), 3, .2)
    initial = Counter({0: 1})
    terminal, fit = CountBank(scenario, [0]).refit(initial)
    event = dict(word=0, threshold=1, action=sorted(initial.items()), bank=[0], query=-1, refit=-1, move=0,
                 kind='drop', gain=fit['moves'][0]['gain'])
    primary, completion = support_completion(scenario, terminal, [0])
    meta = dict(cancellation_action=sorted(terminal.items()), bank=[0], complete=True,
                continuation={'queries': []}, support_completion=completion)
    return scenario, event, terminal, primary, meta


def trace(meta):
    keys = ('pattern', 'list_size', 'pre_action_sha256', 'primary_context_seen', 'llr_sha256', 'ids', 'new_ids', 'cache_hit')
    return [{key:row[key] for key in keys} for row in meta['queries']]


class TerminalRescueTest(unittest.TestCase):
    def test_original_32_12_windows_match_frozen_controls_and_standalone_reconciliation(self):
        scenario, event, terminal, _, meta = fixture()
        current, old = action_hash(terminal), action_hash(Counter({0: 1}))
        contexts = [dict(list_size=128, pattern=0, pre_action_sha256=current),
                    dict(list_size=512, pattern=1, pre_action_sha256=current),
                    dict(list_size=128, pattern=2, pre_action_sha256=old)]
        for previous, name in [('terminal128', 'terminal12832'), ('terminal512', 'terminal51212')]:
            old_output, old_bank, old_meta = old_branch(scenario, event, terminal, [0], contexts, mode=previous)
            action, bank, actual = terminal_window(scenario, terminal, [0], contexts, name=name)
            self.assertEqual(trace(actual), trace(old_meta))
            self.assertEqual(actual['branch_action'], old_meta['branch_action'])
            self.assertEqual(actual['branch_bank'], old_meta['branch_bank'])
            self.assertEqual(actual['allocation_skipped_patterns'], old_meta['allocation_skipped_patterns'])
            self.assertEqual(actual['initial_refit']['moves'], old_meta['initial_refit']['moves'])
            self.assertEqual([r['meta']['moves'] for r in actual['refits']], [r['meta']['moves'] for r in old_meta['refits']])
            fit, _ = CountBank(scenario, bank).refit(terminal)
            completed, _ = support_completion(scenario, fit, bank)
            self.assertEqual((completed, bank), (old_output, old_bank))
            self.assertEqual(sorted(action.items()), actual['branch_action'])

    def test_short_windows_are_prefixes_of_long_controls_so_bank_exclusivity_is_impossible(self):
        scenario, _, terminal, _, _ = fixture()
        banks = []
        for short, long in [('terminal12832', 'terminal12864'), ('terminal51212', 'terminal51224')]:
            _, short_bank, small = terminal_window(scenario, terminal, [0], [], name=short)
            _, long_bank, large = terminal_window(scenario, terminal, [0], [], name=long)
            self.assertEqual(trace(small), trace(large)[:len(small['queries'])])
            self.assertTrue(short_bank <= long_bank)
            banks.append((short_bank, long_bank))
        self.assertFalse((banks[0][0] | banks[1][0]) - (banks[0][1] | banks[1][1]))

    def test_independent_windows_union_every_complete_ID_and_fit_original_terminal(self):
        scenario, event, terminal, primary, meta = fixture()
        old_meta, old_primary, old_y = copy.deepcopy(meta), primary.copy(), scenario.y.copy()
        action, bank, result = rescue(scenario, primary, meta, event)
        expected_bank = set(meta['bank'])
        for window in result['windows'].values():
            expected_bank.update(window['bank'])
            self.assertEqual(window['meta']['initial_action'], sorted(terminal.items()))
            self.assertEqual(window['meta']['initial_bank'], meta['bank'])
        self.assertEqual(bank, expected_bank)
        expected, _ = CountBank(scenario, bank).refit(terminal)
        expected, _ = support_completion(scenario, expected, bank)
        self.assertEqual(action, expected)
        self.assertEqual(result['merge']['initial_action'], sorted(terminal.items()))
        self.assertEqual(meta, old_meta)
        self.assertEqual(primary, old_primary)
        np.testing.assert_array_equal(scenario.y, old_y)

    def test_no_event_returns_already_completed_primary_without_any_query_or_count_fit(self):
        scenario, _, _, primary, meta = fixture()
        with patch('framework.polar_terminal_rescue.terminal_window', side_effect=AssertionError('query')):
            with patch('framework.polar_terminal_rescue.CountBank', side_effect=AssertionError('refit')):
                for mode in MODES:
                    action, bank, result = rescue(scenario, primary, meta, None, mode=mode)
                    self.assertEqual(action, primary)
                    self.assertEqual(bank, set(meta['bank']))
                    self.assertEqual(result['windows'], {})
                    self.assertIsNone(result['merge'])

    def test_incomplete_primary_does_not_launch_extension(self):
        scenario, event, _, primary, meta = fixture()
        meta['complete'] = False
        with patch('framework.polar_terminal_rescue.terminal_window', side_effect=AssertionError('query')):
            action, _, result = rescue(scenario, primary, meta, event)
        self.assertEqual(action, primary)
        self.assertFalse(result['complete'])


if __name__ == '__main__':
    unittest.main()
