"""Finite complete-source checks for one-outside scalar laws and the explicit product approximation."""

from collections import Counter
import copy
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_one_outside import OneOutsideMarginal
from framework.polar_count_cavity import action_hash
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import PolarModel, PolarScenario

JOB = Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'
sys.path.insert(0, str(JOB))
SPEC = importlib.util.spec_from_file_location('one_outside_driver', JOB / 'diagnose_one_outside.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def fixture():
    code = PolarCode(3, 8, 4, 8)
    positions = np.array([np.arange(8), np.arange(4, 12)])
    amplitudes = np.tile(np.sqrt(np.arange(1, 9) / 36), (2, 1))
    return PolarModel(code, positions, amplitudes, 13)


class OneOutsideTest(unittest.TestCase):
    def test_component_counts_and_densities_equal_full_source_including_constants(self):
        model = fixture()
        waveforms = np.column_stack([model.waveform(word) for word in range(1 << model.B)])
        self.assertIn(0, model.keys)
        for bank in ([], [0, 5, 8], list(range((1 << model.B) - 1))):
            provider = OneOutsideMarginal(model, .17)
            provider.extend(bank)
            outside = sorted(set(range(1 << model.B)) - set(bank))
            resources = np.arange(model.n)
            shifts, logmass = provider.components(resources)
            for j in resources:
                actual = Counter()
                for shift, weight in zip(shifts[j], logmass[j]):
                    if np.isfinite(weight):
                        actual[float(shift)] += round(math.exp(weight))
                self.assertEqual(actual, Counter(waveforms[j, outside]))
            for value in [-30., -.7, 0., 1.2, 30.]:
                expected = logsumexp(-np.square(value - waveforms[:, outside]) / .34, axis=1)
                expected -= math.log(len(outside)) + .5 * math.log(2 * math.pi * .17)
                np.testing.assert_allclose(provider.log_density(resources, np.full(model.n, value)), expected, atol=2e-12)

    def test_raw_residual_llr_and_repeated_message_companion(self):
        model = fixture()
        provider = OneOutsideMarginal(model, .03)
        provider.extend([0, 5, 8])
        outside = sorted(set(range(1 << model.B)) - provider.ids)
        waveforms = np.column_stack([model.waveform(word) for word in outside])
        for pattern in range(model.p):
            raw = np.linspace(-2, 2, model.code.n)
            amplitude = model.amplitudes[pattern]
            local = waveforms[model.positions[pattern]]
            expected = logsumexp(-np.square((raw-amplitude)[:, None]-local) / .06, axis=1)
            expected -= logsumexp(-np.square((raw+amplitude)[:, None]-local) / .06, axis=1)
            np.testing.assert_allclose(provider.llr(pattern, raw), expected, atol=1e-12)
        target = outside[0]
        pattern, symbols = model.symbols(target)
        self.assertIn(target, outside)
        result = provider.llr(pattern, 2 * symbols)
        self.assertTrue(np.isfinite(result).all())

    def test_shared_nuisance_dependence_is_not_a_product_channel(self):
        model = fixture()
        provider = OneOutsideMarginal(model, .17)
        provider.extend([0, 5, 8])
        words = sorted(set(range(1 << model.B)) - provider.ids)
        phi = np.column_stack([model.waveform(word) for word in words])
        raw = np.linspace(-.5, .8, model.n)
        joint = logsumexp(-np.square(raw[:, None]-phi).sum(0) / .34) - math.log(len(words))
        joint -= .5 * model.n * math.log(2 * math.pi * .17)
        product = provider.log_density(np.arange(model.n), raw).sum()
        self.assertGreater(abs(joint-product), .01)

    def test_duplicate_bank_ids_remove_once_and_keys_track_even_nonaccepted_ids(self):
        model = fixture()
        provider = OneOutsideMarginal(model, .1)
        provider.extend([0, 0, 5])
        first = provider.bank_key
        original = provider.llr(0, np.zeros(model.code.n))
        self.assertEqual(provider.extend([5, 0, 5]), [])
        self.assertEqual(first, provider.bank_key)
        np.testing.assert_array_equal(provider.llr(0, np.zeros(model.code.n)), original)
        provider.extend([8])
        self.assertNotEqual(provider.bank_key, first)
        self.assertEqual(provider.encoded_bank_words, 3)

    def test_zero_density_resource_and_zero_channel_and_sign_symmetry_without_constants(self):
        model = PolarModel(PolarCode(2, 2, 0), np.array([[0, 1]]), np.full((1, 2), 1/np.sqrt(2)), 3)
        self.assertNotIn(0, model.keys)
        provider = OneOutsideMarginal(model, .2)
        np.testing.assert_array_equal(provider.llr(0, np.zeros(2)), np.zeros(2))
        raw = np.array([.3, -1.2])
        np.testing.assert_allclose(provider.llr(0, -raw), -provider.llr(0, raw), atol=1e-14)
        expected = -.4**2 / .4 - .5 * math.log(2 * math.pi * .2)
        self.assertAlmostEqual(provider.log_density(np.array([2]), np.array([.4]))[0], expected)

    def test_large_source_exclusion_log_weights_are_finite_and_bounded(self):
        model = PolarModel(PolarCode(87, 128, 16), np.arange(128)[None, :], np.full((1, 128), 1/np.sqrt(128)), 128)
        provider = OneOutsideMarginal(model, .01)
        before = provider.llr(0, np.linspace(-.5, .5, 128))
        provider.extend([0, 1, 2, 2])
        after = provider.llr(0, np.linspace(-.5, .5, 128))
        self.assertTrue(np.isfinite(after).all())
        np.testing.assert_allclose(after, before, atol=2e-12)
        self.assertEqual(provider.stats()['encoded_bank_words'], 3)

    def test_explicit_invalid_support_and_inputs(self):
        model = fixture()
        provider = OneOutsideMarginal(model, .1)
        for kwargs in ({'outside_count': 1}, {'outside_count': 3}):
            with self.assertRaises(ValueError):
                provider.llr(0, np.zeros(8), **kwargs)
        for ids in ([1.5], [-1], [1 << model.B], range(1 << model.B)):
            with self.assertRaises(ValueError):
                provider.extend(ids)
        with self.assertRaises(ValueError):
            provider.llr(0, np.full(8, np.nan))
        with self.assertRaises(ValueError):
            OneOutsideMarginal(model, 0.)

    def test_private_cache_respects_raw_bytes_pattern_and_historical_bank_law(self):
        model = fixture()
        scenario = PolarScenario(model, 2*model.waveform(2)+model.waveform(8), 3, .1)
        terminal = Counter({8: 1})
        raw = (scenario.y-model.waveform(8))[model.positions[0]]
        gaussian = 2*model.amplitudes[0]*raw/(scenario.noise_var+1/model.n)
        ordinary = PolarCode(model.b, model.code.n, model.code.crc_bits, 128)
        payloads, _ = ordinary.decode_list(gaussian)
        old_ids = [model.word(0, payload) for payload in payloads]
        contexts = [dict(query=i, pattern=0, raw=raw.copy(), gaussian=gaussian.copy(), old_ids=old_ids,
                         action_sha256='finite', bank=(8,) if i < 2 else (8, 9)) for i in range(3)]
        outputs = {}
        for mode in DRIVER.MODES:
            action, bank, meta = DRIVER.run_arm(scenario, contexts, terminal, [8, 9], mode)
            self.assertTrue(meta['complete'])
            self.assertLessEqual(action.total(), scenario.k)
            self.assertTrue(set([8, 9]).issubset(bank))
            self.assertEqual(meta['actual_scl_calls'], 2 if mode == 'marginal128' else 1)
            self.assertEqual(meta['queries'][1]['cache_hit'], True)
            self.assertEqual(meta['queries'][2]['cache_hit'], mode != 'marginal128')
            self.assertGreaterEqual(meta['other_seconds'], -.001)
            outputs[mode] = (action, bank)
        repeated = DRIVER.run_arm(scenario, contexts, terminal, [8, 9], 'marginal128')
        self.assertEqual(outputs['marginal128'], repeated[:2])
        self.assertEqual(terminal, Counter({8: 1}))

    def test_historical_initial_fit_extensions_and_original_y_objective_are_verified(self):
        model = fixture()
        scenario = PolarScenario(model, model.waveform(8), 3, .01)
        bank = CountBank(scenario, [8])
        initial = Counter({8: 1})
        action, initial_fit = bank.refit(initial)
        self.assertEqual(scenario.k-action.total(), 2)
        raw = scenario.y-bank.matrix @ bank.vector(action)
        llr = 2*model.amplitudes[0]*raw[model.positions[0]]/(scenario.noise_var+1/model.n)
        payloads, _ = PolarCode(model.b, model.code.n, model.code.crc_bits, 128).decode_list(llr)
        ids = [model.word(0, payload) for payload in payloads]
        query = dict(query=0, pattern=0, context='raw', restored=[], pre_action_sha256=action_hash(action),
                     outside_count=2, llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(), ids=ids, refit_index=0)
        query['new_ids'], _ = bank.extend(ids)
        final, final_fit = bank.refit(action)
        meta = dict(initial_refit_action=sorted(action.items()), initial_refit=initial_fit,
                    queries=[query], refits=[{'meta': final_fit}])
        saved = dict(seed=6501, initial_bank=[8], rollback_action=sorted(initial.items()),
                     arms={'raw128': dict(meta=meta, action=sorted(final.items()), bank=bank.words)})
        contexts, _ = DRIVER.historical_contexts(scenario, saved)
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]['bank'], (8,))
        np.testing.assert_array_equal(contexts[0]['raw'], raw[model.positions[0]])
        for kind in ('initial', 'new_ids', 'objective'):
            broken = copy.deepcopy(saved)
            altered = broken['arms']['raw128']['meta']
            if kind == 'initial':
                altered['initial_refit_action'] = []
            elif kind == 'new_ids':
                altered['queries'][0]['new_ids'] = []
            else:
                altered['refits'][0]['meta']['final_objective'] += 1
            with self.assertRaises(AssertionError):
                DRIVER.historical_contexts(scenario, broken)

    def test_advancement_uses_global_ids_and_both_controls(self):
        def row(seed, exclusive, misses):
            value = dict(seed=seed, exclusive_retained=exclusive, context_reconstruction={'seconds': 0})
            for name, count in zip(('baseline', *DRIVER.MODES), misses):
                value[name] = dict(wall_seconds=0, metrics=dict(misses=count, false_copies=0, output_copies=100, bank_misses=0),
                                   meta=dict(complete=True, logical_queries=1, actual_scl_calls=1, seconds=0))
            return value
        rows = [row(1, [17], [3, 3, 1, 3]), row(2, [17], [3, 3, 1, 3])]
        self.assertFalse(DRIVER.summarize(rows)['advance'])
        rows[1]['exclusive_retained'] = [18]
        self.assertTrue(DRIVER.summarize(rows)['advance'])
        rows[1]['seed'] = 1
        self.assertFalse(DRIVER.summarize(rows)['advance'])
        rows[1]['seed'] = 2
        rows[1]['gaussian512']['metrics']['misses'] = 0
        rows[0]['gaussian512']['metrics']['misses'] = 2
        self.assertFalse(DRIVER.summarize(rows)['advance'])


if __name__ == '__main__':
    unittest.main()
