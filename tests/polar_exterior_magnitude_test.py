"""Exact tiny conditional source laws, strict recipient erasure and positive inactive mixture masses."""

from collections import Counter
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_exterior_magnitude import ExteriorMagnitude, exterior_sums, inactive_logmass, sum_tree
from framework.polar_count_cavity import action_hash
from framework.polar_full_pattern import CountBank
from framework.polar_tractable import PolarModel, PolarScenario

JOB = Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'
sys.path.insert(0, str(JOB))
SPEC = importlib.util.spec_from_file_location('exterior_driver', JOB / 'diagnose_exterior_magnitude.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def fixture():
    positions = np.array([np.arange(8), np.arange(4, 12), np.arange(8, 16), np.arange(0, 16, 2)])
    amplitudes = np.array([np.sqrt(np.roll(np.arange(1, 9), q)/36) for q in range(4)])
    return PolarModel(PolarCode(3, 8, 4, 8), positions, amplitudes, 16)


def exact_words(model, raw, pattern, bank, variance):
    words = sorted(set(range(1 << model.B))-set(bank))
    atoms = np.column_stack([model.waveform(word) for word in words])
    outside = np.setdiff1d(np.arange(model.n), model.positions[pattern])
    magnitude = abs(raw[outside, None])
    likelihood = np.logaddexp(-np.square(magnitude-atoms[outside])/(2*variance),
                             -np.square(magnitude+atoms[outside])/(2*variance)).sum(0)
    weights = likelihood-logsumexp(likelihood)
    return words, atoms, weights


class ExteriorMagnitudeTest(unittest.TestCase):
    def test_exact_posterior_scalar_density_and_llr_with_bank_exclusion(self):
        model, variance = fixture(), .17
        raw = np.linspace(-1.1, 1.3, model.n)
        for bank in ([], [0, 9, 17, 31], list(range(8)), [w for w in range(32) if w != 5]):
            provider = ExteriorMagnitude(model, variance)
            provider.extend(bank)
            for pattern in range(model.p):
                words, atoms, word_logweights = exact_words(model, raw, pattern, bank, variance)
                expected = np.bincount(np.asarray(words) >> model.b, weights=np.exp(word_logweights), minlength=model.p)
                logweights, scores, _ = provider.pattern_posterior(pattern, raw)
                np.testing.assert_allclose(np.exp(logweights), expected, atol=2e-14)
                self.assertEqual(scores[pattern], 0.)
                shifts, mass, _ = provider.conditional_components(pattern, raw)
                np.testing.assert_allclose(logsumexp(mass, axis=1), np.zeros(model.code.n), atol=2e-14)
                local = atoms[model.positions[pattern]]
                for value in (-.7, .2, 1.1):
                    expected_density = logsumexp(word_logweights[None, :]-np.square(value-local)/(2*variance), axis=1)
                    actual = logsumexp(mass-np.square(value-shifts)/(2*variance), axis=1)
                    np.testing.assert_allclose(actual, expected_density, atol=2e-13)
                target = model.amplitudes[pattern]
                r = raw[model.positions[pattern]]
                expected_llr = logsumexp(word_logweights[None, :]-np.square((r-target)[:, None]-local)/(2*variance), axis=1)
                expected_llr -= logsumexp(word_logweights[None, :]-np.square((r+target)[:, None]-local)/(2*variance), axis=1)
                np.testing.assert_allclose(provider.llr(pattern, raw), expected_llr, atol=2e-13)

    def test_erased_recipient_values_cannot_enter_pattern_or_component_weights(self):
        model = fixture()
        provider = ExteriorMagnitude(model, .17)
        provider.extend([0, 9, 17, 31])
        raw = .8*np.sin(np.arange(model.n))
        for pattern in range(model.p):
            old = provider.conditional_components(pattern, raw)
            changed = raw.copy()
            changed[model.positions[pattern]] = np.linspace(1e100, 2e100, model.code.n)
            actual = provider.conditional_components(pattern, changed)
            for left, right in zip(old, actual):
                np.testing.assert_array_equal(left, right)

    def test_exterior_signs_are_common_discarded_information_even_for_constant_characters(self):
        model, raw = fixture(), np.linspace(-1.1, 1.3, 16)
        self.assertIn(0, model.keys)
        provider = ExteriorMagnitude(model, .17)
        provider.extend([0, 9])
        for pattern in range(model.p):
            changed = raw.copy()
            outside = np.setdiff1d(np.arange(model.n), model.positions[pattern])
            changed[outside] *= np.where(np.arange(len(outside)) % 2, -1, 1)
            np.testing.assert_array_equal(provider.llr(pattern, raw), provider.llr(pattern, changed))

    def test_same_pattern_repeat_and_single_surviving_source_word(self):
        model, variance, word = fixture(), .07, 5
        provider = ExteriorMagnitude(model, variance)
        provider.extend([w for w in range(32) if w != word])
        raw = 2*model.waveform(word)+np.linspace(-.1, .1, model.n)
        pattern, signs = model.symbols(word)
        logweights, score, _ = provider.pattern_posterior(pattern, raw)
        self.assertEqual(logweights[pattern], 0.)
        self.assertEqual(score[pattern], 0.)
        expected = 2*model.amplitudes[pattern]*(raw[model.positions[pattern]]-signs)/variance
        np.testing.assert_allclose(provider.llr(pattern, raw), expected, atol=1e-13)

    def test_positive_complement_sums_survive_concentration_and_empty_complements(self):
        for logweights in (np.array([0., -1000., -1001., -1002.]), np.array([-np.inf, -2., -3., -4.]), np.zeros(4)):
            mask = np.array([[(value >> bit)&1 for bit in range(4)] for value in range(16)], dtype=bool)
            expected = np.array([logsumexp(logweights[~row]) for row in mask])
            actual = inactive_logmass(logweights, np.flatnonzero(mask.ravel()), len(mask))
            np.testing.assert_allclose(actual, expected, atol=1e-14)
        finite = inactive_logmass(np.array([0., -1000., -1001., -1002.]), np.array([0]), 1)[0]
        self.assertTrue(np.isfinite(finite))
        self.assertLess(finite, -999.)

    def test_exterior_tree_every_subset_and_fullstate_cache_identity(self):
        values = np.array([[.1, -2., .3, 4., -.5, .6, 7., -.8]])
        for mask in range(256):
            excluded = np.array([bit for bit in range(8) if (mask >> bit)&1], dtype=int)
            expected = values[0, [bit for bit in range(8) if not (mask >> bit)&1]].sum()
            self.assertAlmostEqual(exterior_sums(sum_tree(values), excluded)[0], expected, places=13)
        provider, raw = ExteriorMagnitude(fixture(), .17), np.zeros(16)
        provider.llr(0, raw)
        provider.llr(1, raw.copy())
        self.assertEqual(provider.tree_builds, 1)
        self.assertEqual(provider.tree_hits, 1)
        changed = raw.copy(); changed[-1] = np.nextafter(0., 1.)
        provider.llr(0, changed)
        self.assertEqual(provider.tree_builds, 2)
        provider.extend([0, 0, 9])
        provider.llr(0, changed)
        self.assertEqual(provider.tree_builds, 2)
        self.assertEqual(provider.encoded_bank_words, 2)

    def test_product_scalar_law_still_differs_from_joint_inside_evidence(self):
        model, variance, pattern = fixture(), .17, 0
        raw = np.linspace(-1.1, 1.3, model.n)
        _, atoms, logweights = exact_words(model, raw, pattern, [0, 9, 17, 31], variance)
        terms = -np.square(raw[model.positions[pattern], None]-atoms[model.positions[pattern]])/(2*variance)
        joint = logsumexp(logweights+terms.sum(0))
        product = logsumexp(logweights[None, :]+terms, axis=1).sum()
        self.assertGreater(abs(joint-product), .01)

    def test_h2_global_input_and_nonempty_source_requirements_are_explicit(self):
        provider = ExteriorMagnitude(fixture(), .17)
        with self.assertRaises(ValueError):
            provider.llr(0, np.zeros(8))
        with self.assertRaises(ValueError):
            provider.llr(0, np.zeros(16), outside_count=3)
        with self.assertRaises(ValueError):
            provider.extend(range(32))
        with self.assertRaises(ValueError):
            provider.llr(0, np.full(16, np.nan))

    def test_driver_cache_includes_exterior_raw_bytes_and_bank_law(self):
        model = fixture()
        scenario = PolarScenario(model, 2*model.waveform(2)+model.waveform(8), 3, .1)
        terminal = Counter({8: 1})
        original = scenario.y-model.waveform(8)
        changed = original.copy(); changed[15] += .3
        globals = [original, changed]
        gaussian = 2*model.amplitudes[0]*original[model.positions[0]]/(scenario.noise_var+1/model.n)
        payloads, _ = PolarCode(model.b, model.code.n, model.code.crc_bits, 128).decode_list(gaussian)
        old_ids = [model.word(0, payload) for payload in payloads]
        contexts = []
        for index, state in enumerate([0, 0, 1, 1]):
            key = globals[state].tobytes()
            contexts.append(dict(query=index, pattern=0, raw=globals[state][model.positions[0]].copy(),
                gaussian=gaussian.copy(), old_ids=old_ids, action_sha256=f'finite{state}',
                bank=(8,) if index < 3 else (8, 9), global_raw=np.frombuffer(key, dtype=np.float64),
                global_raw_bytes=key, global_raw_sha256=hashlib.sha256(key).hexdigest(), raw_state_id=state))
        for mode in DRIVER.MODES:
            action, bank, meta = DRIVER.run_arm(scenario, contexts, terminal, [8, 9], mode)
            self.assertTrue(meta['complete'])
            self.assertLessEqual(action.total(), scenario.k)
            self.assertTrue({8, 9} <= bank)
            self.assertEqual(meta['actual_scl_calls'], 3 if mode == 'exterior128' else 1)
            if mode == 'exterior128':
                self.assertEqual(meta['referenced_global_raw_bytes'], 2*model.n*8)
                self.assertEqual(meta['provider']['tree_builds'], 2)
                self.assertEqual(meta['provider']['tree_hits'], 1)
        contexts[2]['raw_state_id'] = 0
        with self.assertRaisesRegex(AssertionError, 'different complete bytes'):
            DRIVER.run_arm(scenario, contexts, terminal, [8, 9], 'exterior128')
        contexts[2]['raw_state_id'] = 1
        altered = contexts[0]['global_raw'].copy()
        self.assertEqual(altered[15], 0.)
        altered[15] = -0.
        contexts[0]['global_raw'] = altered
        with self.assertRaisesRegex(AssertionError, 'bytes and array disagree'):
            DRIVER.run_arm(scenario, contexts, terminal, [8, 9], 'exterior128')

    def test_historical_reconstruction_interns_complete_raw_states(self):
        model = fixture()
        scenario = PolarScenario(model, model.waveform(8), 3, .01)
        initial, ids = Counter({8: 1}), list(range(9))
        bank = CountBank(scenario, ids)
        action, fit = bank.refit(initial)
        self.assertEqual(action, initial)
        raw = scenario.y-bank.matrix@bank.vector(action)
        llr = 2*model.amplitudes[0]*raw[model.positions[0]]/(scenario.noise_var+1/model.n)
        payloads, _ = PolarCode(model.b, model.code.n, model.code.crc_bits, 128).decode_list(llr)
        found = [model.word(0, payload) for payload in payloads]
        self.assertTrue(set(found) <= set(ids))
        queries = [dict(query=index, pattern=0, context='raw', restored=[], pre_action_sha256=action_hash(action),
            outside_count=2, llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(), ids=found, new_ids=[], refit_index=None)
            for index in range(2)]
        saved = dict(seed=6501, initial_bank=ids, rollback_action=sorted(initial.items()),
            arms={'raw128':dict(action=sorted(action.items()), bank=ids,
                meta=dict(initial_refit_action=sorted(action.items()), initial_refit=fit, queries=queries, refits=[]))})
        contexts, meta = DRIVER.historical_contexts(scenario, saved)
        self.assertEqual(meta['global_raw_states'], 1)
        self.assertEqual(meta['global_raw_bytes'], model.n*8)
        self.assertIs(contexts[0]['global_raw_bytes'], contexts[1]['global_raw_bytes'])
        self.assertTrue(np.shares_memory(contexts[0]['global_raw'], contexts[1]['global_raw']))
        self.assertFalse(contexts[0]['global_raw'].flags.writeable)
        np.testing.assert_array_equal(contexts[0]['global_raw'], raw)

    def test_scientific_gate_requires_global_exclusives_distinct_frames_and_both_miss_gains(self):
        def row(seed, word):
            value = dict(seed=seed, exclusive_retained=[word], context_reconstruction={'seconds':0})
            for name in ('baseline', *DRIVER.MODES):
                value[name] = dict(wall_seconds=0, metrics=dict(misses=1 if name == 'exterior128' else 3,
                    false_copies=0, output_copies=100, bank_misses=0),
                    meta=dict(complete=True, logical_queries=1, actual_scl_calls=1, seconds=0))
            return value
        rows = [row(1, 17), row(2, 18)]
        self.assertTrue(DRIVER.summarize(rows)['advance'])
        rows[1]['seed'] = 1
        self.assertFalse(DRIVER.summarize(rows)['advance'])
        rows[1]['seed'] = 2; rows[1]['exclusive_retained'] = [17]
        self.assertFalse(DRIVER.summarize(rows)['advance'])
        rows[1]['exclusive_retained'] = [18]; rows[0]['gaussian512']['metrics']['misses'] = 0
        self.assertFalse(DRIVER.summarize(rows)['advance'])


if __name__ == '__main__':
    unittest.main()
