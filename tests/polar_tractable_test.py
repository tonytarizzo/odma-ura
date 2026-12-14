"""Exhaustive finite checks for procedural polar proposals and count decisions."""

import itertools
import importlib.util
from collections import Counter
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from benchmarks.polar_decoders import build_encoder, normalized_config
from framework.polar_decoder_core import Scenario, allocate, count_tails
from framework.polar_decoders import run
from framework.polar_tractable import (ListProposal, ParityProposal, ParityReference, PolarModel, PolarScenario, Work,
                                      bits, integer, sparse_readout, tractable_beam)

spec = importlib.util.spec_from_file_location("beam_diagnostics", Path(__file__).resolve().parents[1] /
                                             "jobs/037_polar_tractable/diagnose_beam.py")
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


class ReplayRNG:
    """Replay an interior point of each finite sampler branch, with its exact mass checked separately."""

    def __init__(self, uniforms, choice=None):
        self.uniforms, self.choice_value, self.used = uniforms, choice, 0

    def random(self):
        value = self.uniforms[self.used]
        self.used += 1
        return value

    def choice(self, size, p):
        index, expected = self.choice_value
        np.testing.assert_allclose(p, expected, atol=2e-14, rtol=1e-13)
        assert size == len(expected)
        return index


class TractableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        code = PolarCode(3, 4, 0, 8)
        positions = np.array([[0, 1, 2, 3], [1, 2, 4, 5]])
        amplitudes = np.array([[1., 1., 1., 1.], [1., 2., 3., 4.]])
        amplitudes /= np.linalg.norm(amplitudes, axis=1, keepdims=True)
        cls.model = PolarModel(code, positions, amplitudes, 6)
        cls.phi = np.stack([cls.model.waveform(w) for w in range(1 << cls.model.B)], axis=1)
        cls.residual = np.array([.6, -.4, 1.2, -.7, .3, -.2])

    def test_procedural_waveforms_and_mean_match_existing_dense_encoder(self):
        for mapping in ("uniform", "balanced"):
            config = normalized_config({"decoders": ["REF"], "loads": [1], "mapping": mapping})
            base, encoder, phi, _ = build_encoder(config)
            model = PolarModel(base.polar, base.positions, encoder.codebook.amplitudes().detach().numpy(), base.n)
            actual = np.stack([model.waveform(w) for w in range(1 << model.B)], axis=1)
            np.testing.assert_allclose(actual, phi, atol=2e-15)
            np.testing.assert_allclose(model.mean, phi.mean(axis=1), atol=2e-15)
            for word in range(1 << model.B):
                pattern, payload = model.split(word)
                self.assertEqual(model.word(pattern, bits(payload, model.b)), word)
                self.assertEqual(integer(bits(word, model.B)), word)

    def test_parity_inverse_roundtrip_and_physical_scores(self):
        for variance in (.03, .7, 20.):
            for pattern in range(self.model.p):
                ref = ParityReference(self.model, pattern, self.residual, variance, Work(self.model))
                for payload in range(1 << self.model.b):
                    coordinate = ref.coordinates(payload)
                    self.assertEqual(ref.payload(coordinate), payload)
                    self.assertEqual(ref.coordinates(ref.payload(payload)), payload)
                    word = (pattern << self.model.b) | payload
                    self.assertAlmostEqual(ref.score(payload), self.residual @ self.model.waveform(word) / variance, places=12)

    def test_parity_envelope_normalization_and_nested_repairs(self):
        for variance in (.07, .8, 10.):
            previous = np.inf
            for budget in (0, 1, 3, 1 << self.model.b):
                ref = ParityReference(self.model, 1, self.residual, variance, Work(self.model), self.model.b,
                                      max(1, budget), bool(budget))
                payloads = range(1 << self.model.b)
                scores = np.array([ref.score(v) for v in payloads])
                envelope = np.array([ref.envelope(v) for v in payloads])
                logq0 = np.array([ref.base_logq(v) for v in payloads])
                self.assertAlmostEqual(logsumexp(logq0), 0., places=13)
                self.assertAlmostEqual(logsumexp(envelope), ref.log_bound, places=12)
                self.assertTrue(np.all(envelope >= scores - 2e-13))
                self.assertLessEqual(logsumexp(scores), ref.log_bound + 2e-13)
                self.assertLessEqual(ref.log_bound, previous + 2e-13)
                previous = ref.log_bound
                remaining = [v for v in payloads if v not in ref.explored]
                if remaining:
                    self.assertAlmostEqual(logsumexp(logq0[remaining]), ref.log_tau, places=12)
                else:
                    self.assertEqual(ref.log_tau, -np.inf)
                    self.assertAlmostEqual(logsumexp(scores), ref.log_bound, places=12)
                for v in ref.explored:
                    self.assertEqual(ref.envelope(v), ref.score(v))

    def test_exact_sampler_branch_law_matches_repaired_envelope(self):
        for budget in (0, 1, 3, 1 << self.model.b):
            ref = ParityReference(self.model, 1, self.residual, .8, Work(self.model), self.model.b,
                                  max(1, budget), bool(budget))
            count = 1 << self.model.b
            q0 = np.exp([ref.base_logq(v) for v in range(count)])
            coordinates = np.array([ref.coordinates(v) for v in range(count)])
            explored_mass = math.exp(ref.log_za - ref.log_bound)
            law = []
            for payload in range(count):
                if payload in ref.explored:
                    exact_weights = np.exp(np.array([ref.score(v) for v in ref.explored_ids]) - ref.log_za)
                    index = ref.explored_ids.index(payload)
                    rng = ReplayRNG([explored_mass / 2], (index, exact_weights))
                    mass = explored_mass * exact_weights[index]
                else:
                    uniforms = [(1 + explored_mass) / 2] if ref.explored else []
                    remaining = np.array([v not in ref.explored for v in range(count)])
                    mass = 1 - explored_mass
                    for bit in range(self.model.b):
                        one = ((coordinates >> bit) & 1).astype(bool)
                        probability = q0[remaining & one].sum() / q0[remaining].sum()
                        value = bool((coordinates[payload] >> bit) & 1)
                        uniforms.append(probability / 2 if value else (1 + probability) / 2)
                        mass *= probability if value else 1 - probability
                        remaining &= one if value else ~one
                    rng = ReplayRNG(uniforms)
                self.assertEqual(ref.draw(rng), payload)
                self.assertEqual(rng.used, len(rng.uniforms))
                law.append(mass)
            np.testing.assert_allclose(law, np.exp([ref.envelope(v) - ref.log_bound for v in range(count)]), atol=2e-14)
            self.assertAlmostEqual(sum(law), 1., places=13)

    def test_pattern_proposal_keeps_physical_cross_pattern_constants(self):
        for repair in (False, True):
            q = ParityProposal(Work(self.model), self.residual, .4, repair, 2, 4)
            words = range(1 << self.model.B)
            probability = np.exp([q.logq(w) for w in words])
            self.assertAlmostEqual(probability.sum(), 1., places=13)
            for word in words:
                pattern, payload = self.model.split(word)
                self.assertAlmostEqual(q.logq(word), q.references[pattern].envelope(payload) - q.log_z, places=13)
            exact = ParityProposal(Work(self.model), self.residual, .4, True, self.model.b, 1 << self.model.b)
            physical = self.residual @ self.phi / .4
            np.testing.assert_allclose([exact.logq(w) for w in words], physical - logsumexp(physical), atol=2e-14)

    def test_sparse_count_tails_and_allocation_match_dense_with_collisions(self):
        states = [(0, 0, 0), (0, 2, 5), (2, 2, 5), (0, 5, 5)]
        weights = np.array([.15, .2, .4, .25])
        expected = count_tails(np.array(states), weights, 8)
        counts, rows = sparse_readout(states, weights, 3)
        actual = np.zeros_like(expected)
        for word, tails in rows:
            actual[word, :len(tails)] = tails
        np.testing.assert_allclose(actual, expected, atol=2e-15)
        hard = np.zeros(8, dtype=int)
        for word, count in counts.items():
            hard[word] = count
        np.testing.assert_array_equal(hard, allocate(expected, 3))
        counts, _ = sparse_readout([(5, 5), (2, 2)], [.5, .5], 2)
        self.assertEqual(counts, {2: 2})

    def test_full_width_beams_recover_exact_count_posterior(self):
        for method in ("scl", "basis"):
            for k in (1, 2, 3):
                y = self.residual + self.phi[:, [1] * k].sum(axis=1)
                scenario = PolarScenario(self.model, y, k, .6)
                width = math.comb((1 << self.model.B) + k - 1, k)
                counts, meta = tractable_beam(scenario, width=width, patterns=self.model.p, list_size=8,
                                             flip_order=self.model.b, max_refine=8, candidate_method=method)
                expected_counts, ref = run("REF", Scenario(self.phi, y, k, .6))
                actual_tails = np.zeros_like(ref["tails"])
                actual_counts = np.zeros(len(expected_counts), dtype=int)
                for word, tails in meta["tail_probabilities"]:
                    actual_tails[word, :len(tails)] = tails
                for word, count in counts.items():
                    actual_counts[word] = count
                self.assertEqual(meta["retained_states"], width)
                np.testing.assert_allclose(actual_tails, ref["tails"], atol=5e-14)
                np.testing.assert_array_equal(actual_counts, expected_counts)

    def test_single_and_pair_metropolis_kernels_preserve_physical_posterior(self):
        for method in ("parity", "refined", "cached", "scl", "joint", "xor"):
            size = 2 if method in ("joint", "xor") else 1
            work = Work(self.model)
            if method in ("parity", "refined", "cached"):
                center = self.residual + .4 if method == "cached" else self.residual
                proposal = ParityProposal(work, center, .7, method != "parity", 1, 3)
                logq = lambda words: proposal.logq(words[0])
            else:
                proposal = ListProposal(work, self.residual, .7, self.model.p, 4, .15,
                                        method if size == 2 else None)
                logq = proposal.logq
            states = list(itertools.product(range(1 << self.model.B), repeat=size))
            q = np.exp([logq(words) for words in states])
            self.assertAlmostEqual(q.sum(), 1., places=12)
            self.assertTrue(np.all(q > 0))
            likelihood = np.array([-np.square(self.residual - self.phi[:, words].sum(axis=1)).sum() / 1.4
                                   for words in states])
            p = np.exp(likelihood - logsumexp(likelihood))
            ratio = likelihood[None, :] - likelihood[:, None] + np.log(q[:, None]) - np.log(q[None, :])
            transition = q[None, :] * np.exp(np.minimum(0., ratio))
            transition[np.diag_indices(len(states))] += 1 - transition.sum(axis=1)
            np.testing.assert_allclose(p[:, None] * transition, p[None, :] * transition.T, atol=2e-14)
            np.testing.assert_allclose(p @ transition, p, atol=2e-14)
            if size == 2:
                different_patterns = [i for i, words in enumerate(states)
                                      if self.model.split(words[0])[0] != self.model.split(words[1])[0]]
                np.testing.assert_allclose(q[different_patterns], .15 / (1 << (2 * self.model.B)), atol=1e-16)

    def test_registered_receivers_match_procedural_and_legacy_readout(self):
        sparse_scenario = PolarScenario(self.model, self.residual, 2, .7)
        dense_scenario = Scenario(self.phi, self.residual, 2, .7)
        for number in range(25, 33):
            name = f"DEC-{number}"
            params = {"patterns": 2, "list_size": 4, "max_refine": 3, "seed": 741}
            params.update({"width": 4} if number < 27 else {"samples": 4, "burn_in": 0, "init_width": 2, "cache_centers": 1})
            counts, meta = run(name, sparse_scenario, **params)
            dense, adapted = run(name, dense_scenario, model=self.model, **params)
            self.assertEqual(counts, {int(w): int(dense[w]) for w in np.flatnonzero(dense)})
            self.assertEqual(meta["tail_probabilities"], adapted["tail_probabilities"])
            self.assertEqual(meta["work"], adapted["work"])
            self.assertFalse(meta["legacy_dense_adapter"])
            self.assertTrue(adapted["legacy_dense_adapter"])
            self.assertFalse(meta["full_alphabet_scan"])
            self.assertEqual(sum(counts.values()), 2)
            self.assertAlmostEqual(sum(sum(row) for _, row in meta["tail_probabilities"]), 2., places=12)
            if number in (30, 31):
                self.assertEqual(meta["work"]["pair_moves"], 2)
                self.assertEqual(meta["work"]["single_moves"], 2)


class DiagnosticTests(unittest.TestCase):
    def test_nonuniform_mean_and_distinct_target_averaged_regret_bounds(self):
        # A finite stochastic channel independently checks the source-only bounds; no AWGN approximation.
        m, k = 4, 3
        pi = np.array([.55, .25, .15, .05])
        tuples = list(itertools.combinations_with_replacement(range(m), k))
        counts = np.array([[words.count(w) for w in range(m)] for words in tuples])
        prior = np.array([math.factorial(k)*math.prod(pi**a)/math.prod(math.factorial(c) for c in a) for a in counts])
        channel = np.random.default_rng(5102).dirichlet(np.full(7, .2), size=len(counts))
        gains = np.minimum(counts[:, None, :], counts[None, :, :]).sum(2)
        distinct = (counts.max(1) <= 1)
        mean_regret = distinct_regret = 0.
        for likelihood in channel.T:
            evidence = prior @ likelihood
            probability = prior*likelihood/evidence
            utilities = probability @ gains
            mean = probability @ counts
            action = np.zeros(m, dtype=int)
            action[np.argsort(-mean, kind="stable")[:k]] = 1
            gap = (utilities.max()-probability @ np.minimum(counts, action).sum(1))/k
            self.assertLessEqual(gap, probability @ (k-np.count_nonzero(counts, axis=1))/k+1e-14)
            mean_regret += evidence*gap
            q = probability*distinct/(probability @ distinct)
            chosen = np.argmax(q @ gains)
            gap = (utilities.max()-utilities[chosen])/k
            self.assertLessEqual(gap, 1-probability @ distinct+1e-14)
            distinct_regret += evidence*gap
        expected_excess = k-np.sum(1-(1-pi)**k)
        self.assertAlmostEqual(prior @ (k-np.count_nonzero(counts, axis=1)), expected_excess, places=13)
        self.assertLessEqual(mean_regret, expected_excess/k+1e-14)
        self.assertLessEqual(expected_excess/k, (k-1)/2*(pi @ pi)+1e-14)
        self.assertLessEqual(distinct_regret, 1-prior @ distinct+1e-14)

    def test_nonuniform_distinct_probability_and_tilt_partition_identity(self):
        score = np.array([-2., .7, 1.4, -.3, 2.1])
        probability = np.exp(score-logsumexp(score))
        for count in (0, 1, 2, 3, 5, 6):
            tuples = list(itertools.permutations(range(len(score)), count))
            expected = sum(math.prod(probability[list(words)]) for words in tuples)
            actual = diagnostics.no_repeat_probability(probability, count)
            self.assertAlmostEqual(actual, expected, places=13)
            if 0 < count <= len(score):
                uniform = math.prod(1-i/len(score) for i in range(count))
                lhs = logsumexp([score[list(words)].sum() for words in tuples])-math.log(len(tuples))
                rhs = count*(logsumexp(score)-math.log(len(score)))+math.log(actual/uniform)
                self.assertAlmostEqual(lhs, rhs, places=13)

    def test_rare_prior_repeats_do_not_make_slot_product_posterior_distinct(self):
        # Exact posterior is a uniform permutation of a known four-word set, with no repeated word.
        # Its symmetric one-slot marginal is uniform on that set even in a huge original alphabet.
        k, m = 4, 2**100
        prior_repeat_bound = math.comb(k, 2)/m
        product_repeat = 1-diagnostics.no_repeat_probability(np.full(k, 1/k), k)
        self.assertLess(prior_repeat_bound, 1e-28)
        self.assertAlmostEqual(product_repeat, 1-math.factorial(k)/k**k)
        self.assertGreater(product_repeat, .9)

    def test_character_cell_partition_bounds_and_large_independent_rank(self):
        rng = np.random.default_rng(521)
        for _ in range(12):
            coefficients = {g:float(a) for g,a in enumerate(rng.normal(size=8))}
            lo, hi, _ = diagnostics.character_cell_interval(coefficients)
            values = [sum(a*(-1 if (g & word).bit_count() % 2 else 1) for g,a in coefficients.items())
                      for word in range(8)]
            exact = logsumexp(values)-math.log(8)
            self.assertLessEqual(lo, exact+1e-13)
            self.assertGreaterEqual(hi+1e-13, exact)
        coefficients = {1 << j:.2*(-1)**j for j in range(100)}
        lo, hi, exact = diagnostics.character_cell_interval(coefficients)
        self.assertTrue(exact)
        self.assertAlmostEqual(lo, 100*math.log(math.cosh(.2)), places=12)
        self.assertEqual(lo, hi)

    def test_full_cover_partition_bounds_match_enumeration_and_report_unfinished_cap(self):
        model, phi = TractableTests.model, TractableTests.phi
        theta = np.array([2., -3., 4., .5, -1., 2.])
        exact = logsumexp(theta @ phi)-math.log(phi.shape[1])
        previous = float("inf")
        for budget in (model.p, 8, 1000):
            result = diagnostics.character_partition_interval(model, theta, log_tolerance=0., node_limit=budget)
            self.assertLessEqual(result["log_lower"], exact+1e-12)
            self.assertGreaterEqual(result["log_upper"]+1e-12, exact)
            self.assertLessEqual(result["log_width"], previous+1e-12)
            self.assertLessEqual(result["nodes_created"], budget)
            previous = result["log_width"]
            if budget == model.p:
                self.assertFalse(result["tolerance_met"])
        self.assertTrue(result["tolerance_met"])
        self.assertEqual(result["unresolved_cells"], 0)
        self.assertEqual(result["payload_words_enumerated"], 0)
        np.testing.assert_allclose([result["log_lower"], result["log_upper"]], exact, atol=1e-12)

    def test_character_cumulants_match_enumeration_with_zero_and_repeated_rows(self):
        amplitudes = np.array([np.arange(1,9), np.arange(8,0,-1)], dtype=float)
        amplitudes /= np.linalg.norm(amplitudes, axis=1, keepdims=True)
        model = PolarModel(PolarCode(2, 8, 4, 8), np.array([np.arange(8), np.arange(2, 10)]), amplitudes, 10)
        self.assertIn(0, model.groups)
        self.assertTrue(any(len(rows) > 1 for rows in model.groups.values()))
        phi = np.stack([model.waveform(w) for w in range(1 << model.B)], axis=1)
        rng = np.random.default_rng(133)
        for direction in rng.normal(size=(8, model.n)):
            actual, peak = diagnostics.directional_cumulants(model, direction)
            centered = direction @ (phi-model.mean[:, None])
            expected = [np.mean(centered**2), np.mean(centered**3),
                        np.mean(centered**4)-3*np.mean(centered**2)**2]
            np.testing.assert_allclose(actual, expected, atol=2e-13)
            self.assertLessEqual(peak, min((len(model.groups)+1)**2, 1 << model.b))

    def test_tilted_continuation_keeps_change_of_measure_and_physical_bounds(self):
        model, phi = TractableTests.model, TractableTests.phi
        residual, variance = TractableTests.residual, .3
        for h in (1, 2):
            tuples = np.array(list(itertools.product(range(phi.shape[1]), repeat=h)))
            sums = phi[:, tuples].sum(2).T
            exact = logsumexp(-np.square(residual-sums).sum(1)/(2*variance))-math.log(len(sums))
            gaussian, one, info = diagnostics.tilted_continuation(phi, residual, h, variance)
            self.assertLessEqual(info["log_lower"], exact+1e-12)
            self.assertGreaterEqual(info["log_upper"]+1e-12, exact)
            self.assertLess(info["gradient_inf"], 1e-5)
            if h == 1:
                self.assertAlmostEqual(one, exact, places=12)
        theta = np.linspace(-.5, 1, model.n)
        logz = logsumexp(theta @ phi)-math.log(phi.shape[1])
        logp = theta @ phi-logsumexp(theta @ phi)
        probability = np.exp(logp)
        mean = phi @ probability
        centered = phi-mean[:, None]
        covariance = (centered*probability) @ centered.T
        shifted = residual-variance*theta
        loga = h*logz-theta @ residual+.5*variance*(theta @ theta)
        tilted = logsumexp(-np.square(shifted-sums).sum(1)/(2*variance)+logp[tuples].sum(1))
        self.assertAlmostEqual(loga+tilted, exact, places=12)

    def test_fixed_tilt_beam_exhaustive_width_keeps_physical_counts_and_source(self):
        model, phi = TractableTests.model, TractableTests.phi
        s = PolarScenario(model, TractableTests.residual, 2, .3)
        reference = diagnostics.fitted_tilt(phi, s.y, s.k, s.noise_var)
        counts, meta = diagnostics.covariance_beam(s, phi, width=phi.shape[1]**2, reference=reference)
        expected, info = run("REF", Scenario(phi, s.y, s.k, s.noise_var))
        self.assertEqual(counts, {int(w):int(expected[w]) for w in np.flatnonzero(expected)})
        for word, tails in meta["tail_probabilities"]:
            np.testing.assert_allclose(tails, info["tails"][word, :len(tails)], atol=2e-13)
        # A fixed tilt is only a computational reference: last-depth rankings cancel its terms exactly.
        theta = reference["theta"]
        states = np.array(list(itertools.combinations_with_replacement(range(phi.shape[1]), 2)))
        signals = phi[:, states].sum(2).T
        raw = -np.square(s.y-signals-s.noise_var*theta).sum(1)/(2*s.noise_var)+signals @ theta
        physical = -np.square(s.y-signals).sum(1)/(2*s.noise_var)
        np.testing.assert_allclose(raw-physical, np.full(len(states), s.y @ theta-.5*s.noise_var*(theta @ theta)), atol=2e-13)

    def test_source_interpolation_derivative_and_negative_linear_response(self):
        phi = np.array([[-1., 1.]])
        mean, covariance, variance = np.zeros(1), np.ones((1,1)), .1
        residuals = np.array([[0.], [1.], [6.]])
        base = np.exp(diagnostics.continuation_logs(residuals, phi, mean, covariance, 2, variance))
        one = np.exp(diagnostics.continuation_logs(residuals, phi, mean, covariance, 2, variance, discrete=1))
        exact = sum(np.exp(-np.square(residuals[:, 0]-x-y)/(2*variance)) for x,y in itertools.product((-1,1), repeat=2))/4
        t = 1e-5
        mixed = (1-t)**2*base+2*t*(1-t)*one+t*t*exact
        np.testing.assert_allclose((mixed-base)/t, 2*(one-base)+t*(base-2*one+exact), atol=2e-12)
        self.assertLess((2*one-base)[2], 0)
        self.assertTrue(np.all(exact > 0))

    def test_one_discrete_continuation_has_exact_endpoints_and_correct_prior_normalization(self):
        model, phi = TractableTests.model, TractableTests.phi
        covariance = diagnostics.prior_covariance(model)
        r = np.stack((TractableTests.residual, np.zeros(model.n), phi[:, 0]+phi[:, 1]))
        variance = .23
        actual = diagnostics.continuation_logs(r, phi, model.mean, covariance, 0, variance)
        np.testing.assert_allclose(actual, -np.square(r).sum(1)/(2*variance), atol=2e-13)
        exact = logsumexp(-np.square(r[:, None, :]-phi.T).sum(2)/(2*variance), axis=1)-math.log(phi.shape[1])
        one = diagnostics.continuation_logs(r, phi, model.mean, covariance, 1, variance, discrete=1)
        np.testing.assert_allclose(one, exact, atol=2e-13)
        for h in (2, 4):
            shifted = (r[:, None, :]-phi.T).reshape(-1, model.n)
            base = diagnostics.continuation_logs(shifted, phi, model.mean, covariance, h-1, variance)
            expected = logsumexp(base.reshape(len(r), -1), axis=1)-math.log(phi.shape[1])
            one = diagnostics.continuation_logs(r, phi, model.mean, covariance, h, variance, discrete=1, batch_size=2)
            np.testing.assert_allclose(one, expected, atol=2e-13)
        # Two exact discrete convolutions recover the independent ordered K2 sum, including repetitions.
        shifted = (r[:, None, :]-phi.T).reshape(-1, model.n)
        inside = diagnostics.continuation_logs(shifted, phi, model.mean, covariance, 1, variance, discrete=1)
        twice = logsumexp(inside.reshape(len(r), -1), axis=1)-math.log(phi.shape[1])
        tuples = np.array(list(itertools.product(range(phi.shape[1]), repeat=2)))
        sums = phi[:, tuples].sum(2).T
        expected = logsumexp(-np.square(r[:, None, :]-sums).sum(2)/(2*variance), axis=1)-math.log(len(sums))
        np.testing.assert_allclose(twice, expected, atol=2e-13)

    def test_one_discrete_refinement_need_not_improve_evidence_ordering(self):
        # Generic unit-energy AWGN counterexample; not a polar-specific impossibility result.
        phi = np.array([[.9700022471634587, -.11618920007501128, -.4222622355228845, .8269038024098553],
                        [-.243095949159669, -.993227098797616, -.9064737196693657, -.5623434018107824]])
        r = np.array([[-2.682998815127759, -.29460807805729794], [-.7702131125216294, .7814258144311863]])
        np.testing.assert_allclose(np.square(phi).sum(0), 1, atol=2e-15)
        mean, covariance = phi.mean(1), np.cov(phi, bias=True)
        tuples = np.array(list(itertools.product(range(4), repeat=2)))
        sums = phi[:, tuples].sum(2).T
        exact = logsumexp(-np.square(r[:, None, :]-sums).sum(2)/.2, axis=1)-math.log(16)
        gaussian = diagnostics.continuation_logs(r, phi, mean, covariance, 2, .1)
        refined = diagnostics.continuation_logs(r, phi, mean, covariance, 2, .1, discrete=1)
        self.assertLess(exact[0], exact[1])
        self.assertLess(gaussian[0], gaussian[1])
        self.assertGreater(refined[0], refined[1])

    def test_two_screen_pool_uses_unique_count_weights_and_charges_both_searches(self):
        model, phi = TractableTests.model, TractableTests.phi
        for patterns in (1, 2):
            s = PolarScenario(model, TractableTests.residual, 3, .3)
            counts, meta = diagnostics.pooled_run(s, width=5, patterns=patterns)
            arms = [diagnostics.run(s, width=5, patterns=patterns, screen=screen) for screen in ("raw", "character")]
            states = sorted({tuple(w) for _, m in arms for w in m["retained_states"]})
            self.assertEqual(meta["retained_states"], states)
            scores = np.array([math.lgamma(4)-sum(math.lgamma(c+1) for c in Counter(w).values())
                               -np.square(s.y-phi[:, w].sum(1)).sum()/(2*s.noise_var) for w in states])
            expected, tails = sparse_readout(states, np.exp(scores-logsumexp(scores)), s.k)
            self.assertEqual(counts, expected)
            self.assertEqual(meta["work"]["beam_contexts"], sum(m["work"]["beam_contexts"] for _, m in arms))
            self.assertLessEqual(meta["work"]["beam_contexts"], 2*(1+2*5))
            self.assertEqual(meta["overlap_states"], sum(len(m["retained_states"]) for _, m in arms)-len(states))
            self.assertAlmostEqual(sum(sum(t) for _, t in meta["tail_probabilities"]), s.k, places=12)
            for (_, actual), (_, target) in zip(meta["tail_probabilities"], tails):
                np.testing.assert_allclose(actual, target, atol=2e-13)

    def test_character_covariance_matches_full_alphabet_with_constant_and_repeated_rows(self):
        amplitudes = np.arange(1., 17.).reshape(2, 8)
        amplitudes /= np.linalg.norm(amplitudes, axis=1, keepdims=True)
        repeated = PolarModel(PolarCode(2, 8, 4, 8), np.array([np.arange(8), np.arange(2, 10)]), amplitudes, 10)
        self.assertIn(0, repeated.groups)
        self.assertTrue(any(len(rows) > 1 for rows in repeated.groups.values()))
        for model in (TractableTests.model, repeated):
            phi = np.stack([model.waveform(w) for w in range(1 << model.B)], axis=1)
            centered = phi - phi.mean(1)[:, None]
            np.testing.assert_allclose(model.mean, phi.mean(1), atol=2e-15)
            np.testing.assert_allclose(diagnostics.prior_covariance(model), centered @ centered.T / phi.shape[1], atol=2e-15)
            self.assertGreater(np.linalg.norm(diagnostics.prior_covariance(model) - np.eye(model.n)/model.n), .1)

    def test_covariance_beam_matches_direct_quadratic_child_enumeration(self):
        model, phi = TractableTests.model, TractableTests.phi
        s = PolarScenario(model, TractableTests.residual, 3, .3)
        states, width = [()], 7
        covariance = np.cov(phi, bias=True)
        for depth in range(s.k):
            h = s.k-depth-1
            precision = np.linalg.inv(s.noise_var*np.eye(model.n) + h*covariance)
            candidates = {}
            for parent in states:
                for word in range(phi.shape[1]):
                    child = tuple(sorted((*parent, word)))
                    r = s.y-phi[:, child].sum(1)-h*phi.mean(1)
                    candidates[child] = math.lgamma(depth+2)-sum(math.lgamma(c+1) for c in Counter(child).values())-.5*r@precision@r
            states = sorted(candidates, key=lambda w: (-candidates[w], w))[:width]
        counts, meta = diagnostics.covariance_beam(s, phi, width=width, truth=[0, 0, 1])
        # The CRC0 fixture has exact waveform aliases; different quadratic evaluations can reorder ties.
        self.assertEqual(sorted(tuple(w) for w in meta["retained_states"]), sorted(states))
        expected, tails = sparse_readout(states, np.exp([candidates[w] for w in states]-logsumexp([candidates[w] for w in states])), s.k)
        self.assertEqual(counts, expected)
        self.assertEqual(counts, diagnostics.covariance_beam(s, phi, width=width)[0])
        for (_, actual), (_, target) in zip(meta["tail_probabilities"], tails):
            np.testing.assert_allclose(actual, target, atol=2e-13)

    def test_covariance_beam_exhaustive_width_recovers_exact_count_tails(self):
        model, phi = TractableTests.model, TractableTests.phi
        s = PolarScenario(model, TractableTests.residual, 2, .3)
        tuples = np.array(list(itertools.product(range(phi.shape[1]), repeat=s.k)))
        logp = -np.square(s.y[:, None]-phi[:, tuples].sum(2)).sum(0)/(2*s.noise_var)
        tails = count_tails(tuples, np.exp(logp-logsumexp(logp)), phi.shape[1])
        counts, meta = diagnostics.covariance_beam(s, phi, width=len(tuples))
        expected = allocate(tails, s.k)
        self.assertEqual(counts, {int(w):int(expected[w]) for w in np.flatnonzero(expected)})
        for w, values in meta["tail_probabilities"]:
            np.testing.assert_allclose(values, tails[w, :len(values)], atol=2e-13)

    def test_mean_decision_collision_bound_and_averaging(self):
        # Arbitrary finite observation channel: the risk bound does not require Gaussian noise.
        m, k = 4, 3
        words = list(itertools.combinations_with_replacement(range(m), k))
        counts = np.array([[w.count(i) for i in range(m)] for w in words])
        prior = np.array([math.factorial(k)/math.prod(math.factorial(c) for c in row)/m**k for row in counts])
        rng = np.random.default_rng(1203)
        channel = rng.dirichlet(np.ones(5)*.1, size=len(words))
        averaged_regret = posterior_excess = 0.
        excess = k-np.count_nonzero(counts, axis=1)
        for y in range(channel.shape[1]):
            evidence = prior @ channel[:, y]
            probability = prior * channel[:, y] / evidence
            mean = probability @ counts
            action = np.zeros(m, dtype=int)
            selected = np.argsort(-mean, kind="stable")[:k]
            action[selected] = 1
            utilities = (np.minimum(counts[:, None, :], counts[None, :, :]).sum(2)*probability[:, None]).sum(0)
            utility = probability @ np.minimum(counts, action).sum(1)
            gap = (utilities.max()-utility)/k
            selected_excess = probability @ np.maximum(counts[:, selected]-1, 0).sum(1)
            self.assertLessEqual(gap, selected_excess/k+1e-14)
            averaged_regret += evidence*gap
            posterior_excess += evidence*(probability @ excess)
        exact_excess = k-m*(1-(1-1/m)**k)
        self.assertAlmostEqual(posterior_excess, exact_excess, places=13)
        self.assertLessEqual(averaged_regret, exact_excess/k+1e-14)

    def test_prior_collision_bound_is_not_pointwise_and_joint_mass_is_not_required(self):
        m, k, variance = 4, 2, .01
        phi, y = np.eye(m), np.array([2., 0., 0., 0.])
        tuples = np.array(list(itertools.product(range(m), repeat=k)))
        logp = -np.square(y[:, None]-phi[:, tuples].sum(2)).sum(0)/(2*variance)
        probability = np.exp(logp-logsumexp(logp))
        tails = count_tails(tuples, probability, m)
        optimal = allocate(tails, k)
        means = tails.sum(1)
        selected = np.argsort(-means, kind="stable")[:k]
        gap = (sum(tails[w, :c].sum() for w, c in enumerate(optimal))-tails[selected, 0].sum())/k
        self.assertGreater(gap, .49)
        self.assertGreater(gap, (k-1)/(2*m))
        # Disjoint joint laws with identical count tails and a unique common Bayes action.
        first = np.array([[0, 1], [2, 3], [4, 5]])
        second = np.array([[0, 2], [0, 4], [1, 3], [1, 5]])
        t1 = count_tails(first, np.array([.5, .3, .2]), 6)
        t2 = count_tails(second, np.array([.3, .2, .3, .2]), 6)
        np.testing.assert_allclose(t1, t2, atol=1e-15)
        np.testing.assert_array_equal(allocate(t1, k), [1, 1, 0, 0, 0, 0])
        self.assertTrue(set(map(tuple, first)).isdisjoint(set(map(tuple, second))))

    @classmethod
    def setUpClass(cls):
        TractableTests.setUpClass()

    def test_character_bound_against_all_payloads_and_constant_sign(self):
        model, phi = TractableTests.model, TractableTests.phi
        rng = np.random.default_rng(91)
        for _ in range(8):
            residual = rng.normal(size=model.n)
            upper = diagnostics.character_bound(model, residual)
            physical = (residual @ phi).reshape(model.p, -1)
            self.assertTrue(np.all(physical.max(1) <= upper + 2e-14))
        # The triangle bound need not be tight: inconsistent signs on x,y,x+y give 3 versus 1.
        scores = [(-1)**x + (-1)**y - (-1)**(x ^ y) for x, y in itertools.product((0, 1), repeat=2)]
        self.assertEqual(max(scores), 1)

    def test_restricted_character_bounds_and_leaf_equalities(self):
        rng = np.random.default_rng(103)
        for _ in range(10):
            coefficients = dict(enumerate(rng.normal(size=16)))
            for fixed in range(5):
                for prefix in range(1 << fixed):
                    restricted = coefficients
                    for j in range(fixed):
                        restricted = diagnostics.split_characters(restricted, 3 - j, (prefix >> (fixed - j - 1)) & 1)
                    values = [sum(c * (-1)**((g & v).bit_count() % 2) for g, c in coefficients.items())
                              for v in range(prefix << (4 - fixed), (prefix + 1) << (4 - fixed))]
                    bound = diagnostics.coefficient_bound(restricted)
                    self.assertGreaterEqual(bound + 2e-14, max(values))
                    if fixed == 4:
                        self.assertAlmostEqual(bound, values[0], places=13)

    def test_ranked_children_match_exhaustive_with_duplicate_parents_and_counts(self):
        model, phi = TractableTests.model, TractableTests.phi
        rng = np.random.default_rng(104)
        for noise in (.03, .7):
            s = PolarScenario(model, rng.normal(size=model.n), 4, noise)
            states = [(0, 0), (0, 1), (1, 1), (2, 4)]
            explicit = {}
            for parent in states:
                for w in range(phi.shape[1]):
                    child = tuple(sorted((*parent, w)))
                    r = s.y - phi[:, child].sum(1) - model.mean
                    orbit = math.lgamma(4) - sum(math.lgamma(child.count(v) + 1) for v in set(child))
                    explicit[child] = orbit - r @ r / (2 * (noise + 1 / model.n))
            expected = sorted(explicit, key=lambda w: (-explicit[w], w))[:9]
            found, scores, trace = diagnostics.ranked_children(s, Work(model), states, 9)
            self.assertEqual(found, expected)
            np.testing.assert_allclose(scores, [explicit[w] for w in expected], atol=2e-13)
            if trace["frontier_upper"] is not None:
                self.assertLess(trace["frontier_upper"], trace["threshold"] - trace["tolerance"])

    def test_ranked_complete_count_receiver_matches_explicit_beam(self):
        from framework.polar_decoder_combinations import multiset_beam
        model, phi = TractableTests.model, TractableTests.phi
        for k in (1, 2, 4):
            s = PolarScenario(model, TractableTests.residual, k, .3)
            counts, meta = diagnostics.ranked_run(s, width=7)
            explicit, details = multiset_beam(Scenario(phi, s.y, k, s.noise_var), width=7)
            self.assertEqual(counts, {int(w): int(explicit[w]) for w in np.flatnonzero(explicit)})
            for w, values in meta["tail_probabilities"]:
                np.testing.assert_allclose(values, details["tails"][w, :len(values)], atol=2e-12)
            self.assertEqual(sum(counts.values()), k)
            self.assertAlmostEqual(sum(sum(t) for _, t in meta["tail_probabilities"]), k, places=12)

    def test_tied_prefix_search_can_exhaust_payloads_and_cap_is_not_a_certificate(self):
        model = TractableTests.model
        s = PolarScenario(model, np.zeros(model.n), 1, 1.)
        _, _, trace = diagnostics.ranked_children(s, Work(model), [()], 1)
        self.assertEqual(trace["leaves_scored"], 1 << model.B)
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            diagnostics.ranked_run(s, width=1, node_limit=1)
        counts, meta = diagnostics.ranked_run(s, width=32)
        self.assertEqual(sum(counts.values()), 1)
        self.assertIsNone(meta["trace"][0]["threshold"])

    def test_single_slot_barrier_and_omitted_state_mass_bound(self):
        # Generic unit-energy physical example, not a polar-family impossibility claim.
        c, variance = .1, .01
        phi = np.array([[c, c, 1., -1.], [math.sqrt(1-c*c), -math.sqrt(1-c*c), 0., 0.]])
        y = phi[:, :2].sum(1)
        words, info = diagnostics.single_slot_optimum(phi, y, [2, 3], variance)
        self.assertEqual(words, [2, 3])
        self.assertEqual(info["changes"], 0)
        self.assertLess(info["best_nonself_log_gain"], -80)
        r = y - phi[:, words].sum(1)
        d1, d2 = phi[:, 0] - phi[:, 2], phi[:, 1] - phi[:, 3]
        gain = lambda d: (r @ d - d @ d / 2) / variance
        self.assertAlmostEqual(gain(d1 + d2), gain(d1) + gain(d2) - d1 @ d2 / variance, places=12)
        self.assertAlmostEqual(gain(d1 + d2), 2., places=12)
        tuples = np.array(list(itertools.product(range(4), repeat=2)))
        scores = -np.square(y[:, None] - phi[:, tuples].sum(2)).sum(0) / (2 * variance)
        probability = np.exp(scores - logsumexp(scores))
        tails = count_tails(tuples, probability, 4)
        np.testing.assert_array_equal(allocate(tails, 2), [1, 1, 0, 0])
        beam_mass = probability[(tuples[:, 0] == 2) & (tuples[:, 1] == 3)].sum() * 2
        self.assertLessEqual(beam_mass, 1 / (1 + math.exp(2)) + 1e-14)

    def test_trace_replays_beam_and_truth_cannot_change_proposals(self):
        model = TractableTests.model
        s = PolarScenario(model, TractableTests.residual, 3, .6)
        expected, meta = tractable_beam(s, width=5, patterns=2, candidate_method="basis")
        actual, traced = diagnostics.run(s, width=5, patterns=2, truth=[1, 1, 4], phi=TractableTests.phi)
        self.assertEqual(expected, actual)
        self.assertEqual(meta["tail_probabilities"], traced["tail_probabilities"])
        without, _ = diagnostics.run(s, width=5, patterns=2)
        self.assertEqual(without, actual)
        self.assertEqual(len(traced["trace"]), 3)

    def test_excluded_independence_kernel_balance_and_off_diagonal_dominance(self):
        target = np.array([.68, .21, .11])
        proposal = np.array([.87, .09, .04])
        kernels = []
        for excluded in (False, True):
            transition = np.zeros((3, 3))
            for x, y in itertools.permutations(range(3), 2):
                log_ratio = math.log(target[y] * proposal[x] / (target[x] * proposal[y]))
                draw = proposal[y]
                if excluded:
                    draw /= 1 - proposal[x]
                    log_ratio += diagnostics.log_nonself(math.log(proposal[x]))
                    log_ratio -= diagnostics.log_nonself(math.log(proposal[y]))
                transition[x, y] = draw * min(1., math.exp(log_ratio))
            np.fill_diagonal(transition, 1 - transition.sum(1))
            np.testing.assert_allclose(target @ transition, target, atol=2e-15)
            np.testing.assert_allclose(target[:, None] * transition, target[None, :] * transition.T, atol=2e-15)
            kernels.append(transition)
        off_diagonal = ~np.eye(3, dtype=bool)
        self.assertTrue(np.all(kernels[1][off_diagonal] >= kernels[0][off_diagonal]))
        # Uncorrected forced-difference proposals change the target even when q equals pi.
        wrong = target[None, :] / (1 - target[:, None])
        np.fill_diagonal(wrong, 0)
        self.assertGreater(np.max(np.abs(target @ wrong - target)), .1)

    def test_excluded_chain_is_legal_and_samples_retain_rejections(self):
        model = TractableTests.model
        s = PolarScenario(model, TractableTests.residual, 2, .6)
        counts, meta = diagnostics.run(s, width=3, patterns=2, samples=8, burn_in=4, exclude_self=True, seed=57)
        self.assertEqual(sum(counts.values()), 2)
        self.assertEqual(meta["work"]["self_proposals"], 0)
        self.assertGreaterEqual(meta["work"]["proposal_draws"], 12)
        self.assertAlmostEqual(sum(sum(row) for _, row in meta["tail_probabilities"]), 2., places=12)

    def test_larger_native_polar_generators_have_direct_pair_counterexamples(self):
        for b, n, pairs in [(8, 32, [[0, 168], [106, 194]]), (12, 64, [[0, 256], [512, 768]])]:
            code = PolarCode(b, n, 8, 16)
            data = np.array([[bits(v, b) for v in pair] for pair in pairs])
            signs = 1 - 2 * code.encode(data).astype(int)
            np.testing.assert_array_equal(signs[0].sum(0), signs[1].sum(0))
            self.assertEqual(len({tuple(word) for word in signs.reshape(4, n)}), 4)
            if b == 12:
                generator = code.encode(np.eye(b, dtype=np.uint8)).T
                self.assertEqual(len({tuple(row) for row in generator}), n)


if __name__ == "__main__":
    unittest.main()
