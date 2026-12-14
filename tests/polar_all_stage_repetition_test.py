"""Explicit stage providers, archived defaults, complete multiplicities and list512 legality."""

from collections import Counter
import importlib.util
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode, polar_transform
from framework.polar_all_stage_repetition import run
from framework.polar_count_feedback import continue_feedback, run as feedback
from framework.polar_native_repetition import run as native_only
from framework.polar_repetition_scl import RepetitionPolarCode, _repetition_update
from rollback_frames import native
from rollback_progressive import progressive
from diagnose_native_rate_zero import input_snapshot, semantic_signature
from diagnose_count_feedback import trace_signature
from tests.polar_count_cavity_test import smoke_scenario
from tests.polar_repetition_scl_test import recursive_repetition

ARCHIVE = ROOT/'results/polar_dec35_exploration_2026-11-11/repetition/receiver/main/source'


def archived(name, relative):
    if not (ARCHIVE/relative).is_file():
        raise unittest.SkipTest('Archived experiment source is absent from this checkout')
    spec = importlib.util.spec_from_file_location(name, ARCHIVE/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AllStageRepetitionTest(unittest.TestCase):
    def test_archived_default_progressive_all_four_modes(self):
        old = archived('archived_stage_progressive', 'jobs/037_polar_tractable/rollback_progressive.py')
        scenario, _ = smoke_scenario()
        accepted, meta = native(scenario)
        before = input_snapshot(scenario)
        for mode in ('static', 'progressive', 'gated', 'ungated'):
            expected = old.progressive(scenario, list(accepted), meta['valid_ids'], mode)
            default = progressive(scenario, list(accepted), meta['valid_ids'], mode)
            explicit = progressive(scenario, list(accepted), meta['valid_ids'], mode, code_factory=PolarCode)
            self.assertEqual(expected[:3], default[:3])
            self.assertEqual(expected[:3], explicit[:3])
        self.assertEqual(before, input_snapshot(scenario))

    def test_archived_default_continuation_and_complete_receiver(self):
        old = archived('archived_stage_feedback', 'framework/polar_count_feedback.py')
        scenario, _ = smoke_scenario()
        accepted, meta = native(scenario)
        initial, fresh, _, _ = progressive(scenario, list(accepted), meta['valid_ids'], 'ungated')
        ids = set(meta['valid_ids']) | fresh | set(initial)
        saved_initial, saved_ids = initial.copy(), ids.copy()
        expected = old.continue_feedback(scenario, initial, ids, memoize=True)
        for kwargs in ({}, {'code_factory': PolarCode}):
            current = continue_feedback(scenario, initial, ids, memoize=True, **kwargs)
            self.assertEqual(current[:2], expected[:2])
            self.assertEqual(trace_signature(current[2]), trace_signature(expected[2]))
        old_counts, old_meta = old.run(scenario, memoize=True, complete_support=True)
        counts, current = feedback(scenario, memoize=True, complete_support=True)
        self.assertEqual(counts, old_counts)
        self.assertEqual(semantic_signature(current), semantic_signature(old_meta))
        self.assertEqual(initial, saved_initial)
        self.assertEqual(ids, saved_ids)

    def test_factory_is_local_once_per_stage_at_fixed_list_sizes(self):
        scenario, _ = smoke_scenario()
        instances = []

        class Recording(PolarCode):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = 0
                instances.append(self)

            def decode_list(self, llr):
                self.calls += 1
                return super().decode_list(llr)

        before = input_snapshot(scenario)
        counts, meta = feedback(scenario, memoize=True, complete_support=True, query_code_factory=Recording)
        self.assertEqual([code.list_size for code in instances], [512, 128])
        self.assertEqual(instances[0].calls, 32)
        self.assertEqual(instances[1].calls, meta['continuation']['actual_scl_calls'])
        self.assertIsNot(instances[0], instances[1])
        self.assertEqual(before, input_snapshot(scenario))
        self.assertIs(type(scenario.model.code), PolarCode)
        self.assertEqual(counts, feedback(scenario, memoize=True, complete_support=True)[0])

    def test_invalid_factory_configuration_and_layout_are_rejected(self):
        scenario, _ = smoke_scenario()
        accepted, meta = native(scenario)

        def wrong_size(*args):
            return PolarCode(*args[:-1], 1)

        def wrong_mask(*args):
            code = PolarCode(*args)
            code.frozen = ~code.frozen
            return code

        for factory in (wrong_size, wrong_mask, lambda *args: object()):
            with self.assertRaisesRegex(ValueError, 'scenario encoder'):
                progressive(scenario, list(accepted), meta['valid_ids'], 'ungated', code_factory=factory)
            with self.assertRaisesRegex(ValueError, 'scenario encoder'):
                continue_feedback(scenario, Counter(accepted), meta['valid_ids'], code_factory=factory)

    def test_complete_all_stage_receiver_preserves_repeats_and_caller(self):
        scenario, truth = smoke_scenario()
        before = input_snapshot(scenario)
        model, code = scenario.model, scenario.model.code
        reference_counts, reference = native_only(scenario)
        counts, meta = run(scenario)
        self.assertEqual(Counter(counts), truth)
        self.assertEqual(counts, reference_counts)
        self.assertEqual(semantic_signature(meta), semantic_signature(reference))
        self.assertEqual(meta['variant'], 'all_stage_repetition')
        self.assertEqual(meta['query_provider'], 'RepetitionPolarCode')
        self.assertGreaterEqual(meta['total_seconds'], meta['all_stage_repetition_preparation_seconds']+
                                meta['underlying_receiver_seconds'])
        self.assertIs(scenario.model, model)
        self.assertIs(scenario.model.code, code)
        self.assertEqual(before, input_snapshot(scenario))

    def test_list512_repetition_metrics_ancestry_and_zero_ties(self):
        for width in (2, 8, 32):
            alpha = np.sin(np.arange(513*width).reshape(513, width)*.631+.17)
            incoming = np.arange(513)*.071
            fast = _repetition_update(alpha, incoming, 512)
            ordinary = recursive_repetition(alpha, incoming, 512)
            for index in (0, 1, 3):
                np.testing.assert_array_equal(fast[index], ordinary[index])
            np.testing.assert_allclose(fast[2], ordinary[2], rtol=5e-12, atol=5e-12)
            np.testing.assert_array_equal(polar_transform(fast[1]), fast[0])
            zero = _repetition_update(np.zeros_like(alpha), np.zeros(513), 512)
            np.testing.assert_array_equal(zero[3], np.repeat(np.arange(256), 2))
            np.testing.assert_array_equal(zero[1][:, -1], np.tile([0, 1], 256))

    def test_list512_complete_small_crc_code_metrics_and_full_layout(self):
        code = RepetitionPolarCode(3, 16, 4, 512)
        payloads = np.array(list(product((0, 1), repeat=3)), dtype=np.uint8)
        expected = set(map(tuple, payloads))
        for llr in (np.zeros(16), np.sin(np.arange(16)*.21), np.resize([1000., -1000., 0., 0.], 16)):
            words, metrics = code.decode_list(llr)
            self.assertEqual(set(map(tuple, words)), expected)
            direct = np.logaddexp(0., -(1.-2.*code.encode(words))*llr).sum(1)
            np.testing.assert_allclose(metrics, direct, atol=5e-12, rtol=5e-12)
        ordinary, fast = PolarCode(87, 512, 16, 512), RepetitionPolarCode(87, 512, 16, 512)
        np.testing.assert_array_equal(ordinary.information, fast.information)
        np.testing.assert_array_equal(ordinary.frozen, fast.frozen)
        np.testing.assert_array_equal(ordinary.encode(np.eye(87, dtype=np.uint8)), fast.encode(np.eye(87, dtype=np.uint8)))


if __name__ == '__main__':
    unittest.main()
