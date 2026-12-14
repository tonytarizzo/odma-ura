"""Exact small-system checks for decision contrasts; all posterior enumeration is reference-only."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, logsumexp, softmax

from framework.polar_tractable import PolarModel
from tests import polar_posterior_test as reference
from tests.polar_posterior_test import count_states, exact_posterior


def tagged_law(phi, y, k, variance, candidates):
    """Enumerated reference: only the tagged slot is restricted; all nuisance slots use the full alphabet."""
    slots = np.array(list(itertools.product(range(phi.shape[1]), repeat=k - 1)), dtype=int)
    signals = phi.T[slots].sum(1)
    residuals = y - signals
    logg = -np.square(residuals[:, None, :] - phi[:, candidates].T).sum(2) / (2 * variance)
    return slots, logg, softmax(logsumexp(logg, axis=1)), softmax(logg, axis=1)


def sparse_tagged_logweights(model, residual, candidates, variance):
    common = -(residual @ residual + 1) / (2 * variance)
    scores = []
    for word in candidates:
        pattern, symbols = model.symbols(word)
        scores.append(common + residual[model.positions[pattern]] @ symbols / variance)
    return np.array(scores)


def tagged_count_law(slots, logg, candidates):
    in_set = np.isin(slots, candidates).sum(1) + 1
    corrected_logg = logg - np.log(in_set)[:, None]
    return corrected_logg, softmax(logsumexp(corrected_logg, axis=1)), in_set


def tagged_tails(slots, stationary, responsibility, candidates, m):
    counts = np.array([np.bincount(row, minlength=m) for row in slots])
    tagged = np.zeros_like(counts, dtype=float)
    tagged[:, candidates] = responsibility
    return np.array([stationary @ ((counts >= j) + (counts == j - 1) * tagged)
                     for j in range(1, slots.shape[1] + 2)])


def slot_proposal(slots, m, word_prob=None):
    word_prob = np.full(m, 1 / m) if word_prob is None else np.asarray(word_prob)
    lookup = {tuple(row): i for i, row in enumerate(slots)}
    proposal = np.zeros((len(slots), len(slots)))
    for i, row in enumerate(slots):
        for slot in range(slots.shape[1]):
            for word in range(m):
                changed = row.copy()
                changed[slot] = word
                proposal[i, lookup[tuple(changed)]] += word_prob[word] / slots.shape[1]
    return proposal


def tagged_kernels(logg, proposal):
    """Exact marginal MH and refresh-label-then-MH kernels, using the same label-independent proposal."""
    logmass = logsumexp(logg, axis=1)
    responsibility = softmax(logg, axis=1)
    collapsed, refreshed = np.zeros_like(proposal), np.zeros_like(proposal)
    for i, j in zip(*np.nonzero(proposal)):
        if proposal[j, i] == 0:
            continue
        logreverse = math.log(proposal[j, i] / proposal[i, j])
        collapsed[i, j] = proposal[i, j] * math.exp(min(0., logmass[j] - logmass[i] + logreverse))
        acceptance = np.exp(np.minimum(0., logg[j] - logg[i] + logreverse))
        refreshed[i, j] = proposal[i, j] * (responsibility[i] @ acceptance)
    for kernel in (collapsed, refreshed):
        kernel[np.diag_indices_from(kernel)] += 1 - kernel.sum(1)
    return collapsed, refreshed


def lazy_gap(kernel, stationary):
    root = np.sqrt(stationary)
    symmetric = root[:, None] * ((kernel + np.eye(len(kernel))) / 2) / root[None, :]
    np.testing.assert_allclose(symmetric, symmetric.T, atol=2e-12)
    return float(1 - np.linalg.eigvalsh((symmetric + symmetric.T) / 2)[-2])


def triangle_code():
    angles = np.r_[np.arange(3) * 2 * np.pi / 3, np.arange(3) * 2 * np.pi / 3 + np.pi / 6]
    return np.array([np.cos(angles), np.sin(angles)])


def future_bank(phi, h):
    states = count_states(phi.shape[1], h, "iid")
    log_prior = gammaln(h + 1) - gammaln(states + 1).sum(1) - h * math.log(phi.shape[1])
    return states @ phi.T, log_prior


def log_evidence(signals, log_prior, residual, variance):
    return float(logsumexp(log_prior - np.square(signals - residual).sum(1) / (2 * variance)))


def midpoint_contrast(signals, log_prior, y, left, right, variance):
    """Exact finite nuisance integration; this does not provide an inexpensive posterior-mean oracle."""
    delta = left - right
    midpoint = y - (left + right) / 2
    logq = log_prior - np.square(signals - midpoint).sum(1) / (2 * variance)
    logq -= logsumexp(logq)
    projection = signals @ delta
    mean = float(np.exp(logq) @ projection)
    z = (projection - mean) / (2 * variance)
    linear = float((delta @ midpoint - mean) / variance)
    odd = float(logsumexp(logq - z) - logsumexp(logq + z))
    logcosh = np.logaddexp(z, -z) - math.log(2)
    positive = abs(z) > 0
    cubic = float(np.exp(logsumexp(logq[positive] + 3 * np.log(abs(z[positive])) + logcosh[positive])) / 3)
    span_bound = float(np.ptp(projection) ** 3 / (96 * variance ** 3))
    exact = (log_evidence(signals, log_prior, y - left, variance)
             - log_evidence(signals, log_prior, y - right, variance))
    return {"exact": exact, "linear": linear, "odd": odd, "cubic_bound": cubic, "span_bound": span_bound}


def character_projection_span(model, delta, h):
    lower, upper = math.inf, -math.inf
    for p in range(model.p):
        terms = delta[model.positions[p]] * model.amplitudes[p]
        grouped = {g: float(terms[rows].sum()) for g, rows in model.groups.items()}
        constant = grouped.pop(0, 0.)
        radius = sum(abs(value) for value in grouped.values())
        lower, upper = min(lower, constant - radius), max(upper, constant + radius)
    return h * (upper - lower)


def reflected_codes():
    a, b = math.sqrt(.84), .6
    columns = [[1, 0, 0], [-1, 0, 0], [-.4, a, 0], [-.4, -a, 0], [-.4, 0, a], [-.4, 0, -a],
               [.8, b, 0], [.8, -b, 0]]
    first = np.array(columns, dtype=float).T
    second = first.copy()
    second[0, 2:] *= -1
    return first, second


class DecisionContrastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference.PolarPosteriorTests.setUpClass()
        cls.fixture = reference.PolarPosteriorTests

    def test_shared_continuation_scores_equal_exact_count_means(self):
        f = self.fixture
        for k in (1, 2, 3):
            signals, log_prior = future_bank(f.phi, k - 1)
            scores = np.array([log_evidence(signals, log_prior, f.y - x, f.sigma2) for x in f.phi.T])
            states, posterior = exact_posterior(f.phi, f.y, k, f.sigma2, "iid")
            np.testing.assert_allclose(k * softmax(scores), posterior @ states, atol=3e-14)

    def test_midpoint_identity_bounds_and_path_integral(self):
        f = self.fixture
        for h, variance in itertools.product((0, 1, 2), (.05, .3, 1.)):
            signals, log_prior = future_bank(f.phi, h)
            for u, v in ((0, 1), (2, 6), (6, 13)):
                left, right = f.phi[:, u], f.phi[:, v]
                result = midpoint_contrast(signals, log_prior, f.y, left, right, variance)
                self.assertAlmostEqual(result["exact"], result["linear"] + result["odd"], places=11)
                self.assertLessEqual(abs(result["odd"]), min(result["cubic_bound"], result["span_bound"]) + 2e-11)
                delta, midpoint = left - right, f.y - (left + right) / 2

                def projected_mean(t):
                    logq = log_prior - np.square(signals - midpoint - t * delta).sum(1) / (2 * variance)
                    return softmax(logq) @ (signals @ delta)

                integral = quad(projected_mean, -.5, .5, epsabs=1e-11, epsrel=1e-11)[0]
                self.assertAlmostEqual((delta @ midpoint - integral) / variance, result["exact"], places=10)

    def test_symmetric_non_gaussian_projection_cancels_all_even_terms(self):
        z = np.array([-9., -2., 0., 2., 9.])
        logq = np.log([.1, .15, .5, .15, .1])
        self.assertGreater(np.exp(logq) @ z ** 2, 10.)
        self.assertAlmostEqual(logsumexp(logq + z) - logsumexp(logq - z), 0., places=13)

    def test_same_mean_covariance_can_reverse_physical_contrast(self):
        values, moments = [], []
        for phi in reflected_codes():
            np.testing.assert_allclose(np.square(phi).sum(0), 1., atol=1e-14)
            signals, log_prior = future_bank(phi, 1)
            result = midpoint_contrast(signals, log_prior, np.zeros(3), phi[:, 0], phi[:, 1], .3)
            self.assertAlmostEqual(result["linear"], 0., places=13)
            moments.append((phi.mean(1), phi @ phi.T / phi.shape[1]))
            values.append(result["exact"])
        np.testing.assert_allclose(moments[0][0], moments[1][0], atol=1e-14)
        np.testing.assert_allclose(moments[0][1], moments[1][1], atol=1e-14)
        self.assertGreater(abs(values[0]), .01)
        self.assertAlmostEqual(values[0], -values[1], places=13)

    def test_exchange_and_log_error_oscillation_regret_without_normalizer(self):
        rng = np.random.default_rng(92631)
        for _ in range(100):
            means = 3 * rng.dirichlet(np.ones(16))
            exact = np.argsort(-means)[:3]
            error = rng.normal(size=16)
            chosen = np.argsort(-(np.log(means) + error))[:3]
            regret = (means[exact].sum() - means[chosen].sum()) / 3
            self.assertLessEqual(regret, math.tanh(np.ptp(error) / 2) + 1e-14)
            outside = np.setdiff1d(np.arange(16), chosen)
            epsilon = max(0., float(np.max(np.log(means[outside])) - np.min(np.log(means[chosen]))))
            self.assertLessEqual(regret, math.tanh(epsilon / 2) + 1e-14)
            np.testing.assert_array_equal(chosen, np.argsort(-(np.log(means) + error + 10000))[:3])
        for omega in (.01, .5, 3.):
            probability = softmax([omega, 0.])
            self.assertAlmostEqual(probability[0] - probability[1], math.tanh(omega / 2), places=13)

    def test_shortlist_and_count_loss_terms_are_separate(self):
        f = self.fixture
        states, posterior = exact_posterior(f.phi, f.y, 3, f.sigma2, "iid")
        means = posterior @ states
        gains = np.array([posterior @ np.minimum(states, a).sum(1) for a in states])
        excess = posterior @ (3 - (states > 0).sum(1)) / 3
        rng = np.random.default_rng(4292)
        for _ in range(25):
            candidate = rng.choice(16, size=7, replace=False)
            errors = rng.normal(size=7)
            chosen = candidate[np.argsort(-(np.log(means[candidate]) + errors))[:3]]
            action = np.bincount(chosen, minlength=16)
            regret = (gains.max() - posterior @ np.minimum(states, action).sum(1)) / 3
            omitted = means[np.setdiff1d(np.arange(16), candidate)].sum() / 3
            bound = excess + omitted + math.tanh(np.ptp(errors) / 2)
            self.assertLessEqual(regret, bound + 1e-14)

    def test_character_span_covers_future_projection_without_payload_search(self):
        f = self.fixture
        model = PolarModel(f.base.polar, f.base.positions, np.sqrt(f.energy), f.base.n)
        for h, u, v in itertools.product((0, 1, 3), (0, 2), (6, 13)):
            delta = f.phi[:, u] - f.phi[:, v]
            self.assertLessEqual(h * np.ptp(delta @ f.phi), character_projection_span(model, delta, h) + 1e-14)


class TaggedComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference.PolarPosteriorTests.setUpClass()
        cls.fixture = reference.PolarPosteriorTests

    def test_shared_tagged_law_recovers_relative_original_means(self):
        f = self.fixture
        for k, candidates in itertools.product((1, 2, 3), ([0, 2, 6], list(range(0, 16, 2)), list(range(16)))):
            _, _, stationary, responsibility = tagged_law(f.phi, f.y, k, f.sigma2, candidates)
            states, posterior = exact_posterior(f.phi, f.y, k, f.sigma2, "iid")
            means = posterior @ states
            np.testing.assert_allclose(stationary @ responsibility, means[candidates] / means[candidates].sum(), atol=3e-14)

    def test_restricting_nuisance_words_changes_the_comparison_target(self):
        f, candidates = self.fixture, [0, 2, 6]
        slots, _, stationary, responsibility = tagged_law(f.phi, f.y, 3, f.sigma2, candidates)
        within = np.isin(slots, candidates).all(1)
        exact = stationary @ responsibility
        restricted = stationary[within] @ responsibility[within] / stationary[within].sum()
        self.assertGreater(np.max(abs(exact - restricted)), .01)
        self.assertGreater(stationary[~within].sum(), .1)

    def test_uncorrected_tagged_count_tails_are_biased_for_a_proper_subset(self):
        f = self.fixture
        states, posterior = exact_posterior(f.phi, f.y, 3, f.sigma2, "iid")
        errors = []
        for candidates in (list(range(16)), [0, 2, 6]):
            slots, _, stationary, responsibility = tagged_law(f.phi, f.y, 3, f.sigma2, candidates)
            counts = np.array([np.bincount(row, minlength=16) for row in slots])
            tagged = np.zeros_like(counts, dtype=float)
            tagged[:, candidates] = responsibility
            tails = np.array([stationary @ ((counts >= j) + (counts == j - 1) * tagged) for j in (1, 2, 3)])
            exact = np.array([posterior @ (states >= j) for j in (1, 2, 3)])
            errors.append(np.max(abs(tails - exact)))
        self.assertLess(errors[0], 3e-14)
        self.assertGreater(errors[1], .01)

    def test_reciprocal_count_correction_restores_posterior_given_any_candidate_hit(self):
        f = self.fixture
        for k, candidates in itertools.product((1, 2, 3), ([2], [0, 2, 6], list(range(16)))):
            slots, logg, stationary, responsibility = tagged_law(f.phi, f.y, k, f.sigma2, candidates)
            _, corrected, in_set = tagged_count_law(slots, logg, candidates)
            accept = stationary / in_set
            self.assertGreaterEqual(accept.sum(), 1 / k - 1e-14)
            np.testing.assert_allclose(corrected, accept / accept.sum(), atol=1e-14)
            states, posterior = exact_posterior(f.phi, f.y, k, f.sigma2, "iid")
            copies = states[:, candidates].sum(1)
            hit = copies > 0
            conditional = posterior * hit / (posterior @ hit)
            expected = np.array([conditional @ (states >= j) for j in range(1, k + 1)])
            actual = tagged_tails(slots, corrected, responsibility, candidates, 16)
            np.testing.assert_allclose(actual, expected, atol=3e-14)
            size_biased = posterior * copies / (posterior @ copies)
            raw = tagged_tails(slots, stationary, responsibility, candidates, 16)
            raw_expected = np.array([size_biased @ (states >= j) for j in range(1, k + 1)])
            np.testing.assert_allclose(raw, raw_expected, atol=3e-14)

    def test_corrected_kernel_balance_and_domination_preserve_the_count_target(self):
        f, candidates = self.fixture, [0, 2, 6]
        slots, logg, _, _ = tagged_law(f.phi, f.y, 3, f.sigma2, candidates)
        corrected_logg, stationary, _ = tagged_count_law(slots, logg, candidates)
        collapsed, refreshed = tagged_kernels(corrected_logg, slot_proposal(slots, 16))
        for kernel in (collapsed, refreshed):
            flow = stationary[:, None] * kernel
            np.testing.assert_allclose(flow, flow.T, atol=2e-15)
            np.testing.assert_allclose(stationary @ kernel, stationary, atol=2e-15)
        difference = collapsed - refreshed
        np.fill_diagonal(difference, 0.)
        self.assertGreaterEqual(difference.min(), -1e-14)

    def test_count_regret_cost_is_missing_all_candidates_not_missing_one_word(self):
        f = self.fixture
        states, posterior = exact_posterior(f.phi, f.y, 3, f.sigma2, "iid")
        gains = np.array([np.minimum(states, action).sum(1) for action in states])
        unconditional = gains @ posterior
        for candidates in ([2], [0, 2, 6], list(range(0, 16, 2)), list(range(16))):
            hit = states[:, candidates].sum(1) > 0
            missing = float(posterior @ ~hit)
            conditional = posterior * hit / (1 - missing)
            chosen = int(np.argmax(gains @ conditional))
            regret = (unconditional.max() - unconditional[chosen]) / 3
            self.assertLessEqual(regret, missing + 1e-14)

    def test_marginal_mh_dominates_matched_refreshed_kernel_and_keeps_balance(self):
        f = self.fixture
        slots, logg, stationary, _ = tagged_law(f.phi, f.y, 3, f.sigma2, [0, 2, 6])
        for probabilities in (None, np.arange(1., 17) / sum(range(1, 17))):
            proposal = slot_proposal(slots, 16, probabilities)
            collapsed, refreshed = tagged_kernels(logg, proposal)
            for kernel in (collapsed, refreshed):
                np.testing.assert_allclose(kernel.sum(1), 1., atol=1e-14)
                flow = stationary[:, None] * kernel
                np.testing.assert_allclose(flow, flow.T, atol=2e-15)
                np.testing.assert_allclose(stationary @ kernel, stationary, atol=2e-15)
            difference = collapsed - refreshed
            np.fill_diagonal(difference, 0.)
            self.assertGreaterEqual(difference.min(), -1e-14)
            self.assertGreater(difference.max(), .001)
            self.assertGreaterEqual(lazy_gap(collapsed, stationary), lazy_gap(refreshed, stationary) - 2e-13)
        single = tagged_law(f.phi, f.y, 3, f.sigma2, [2])[1]
        a, b = tagged_kernels(single, slot_proposal(slots, 16))
        np.testing.assert_allclose(a, b, atol=1e-14)

    def test_sparse_target_requires_the_residual_norm_factor(self):
        f = self.fixture
        model = PolarModel(f.base.polar, f.base.positions, np.sqrt(f.energy), f.base.n)
        slots, logg, stationary, _ = tagged_law(f.phi, f.y, 3, f.sigma2, [0, 2, 6])
        for i in (0, 3, 25, 127, 255):
            residual = f.y - f.phi[:, slots[i]].sum(1)
            np.testing.assert_allclose(sparse_tagged_logweights(model, residual, [0, 2, 6], f.sigma2), logg[i], atol=3e-14)
        residuals = f.y - f.phi.T[slots].sum(1)
        wrong = softmax(logsumexp(logg, axis=1) + np.square(residuals).sum(1) / (2 * f.sigma2))
        self.assertGreater(abs(wrong - stationary).sum() / 2, .1)

    def test_shared_bounded_readout_retains_discovery_and_count_error_terms(self):
        f, candidates = self.fixture, list(range(0, 16, 2))
        _, _, stationary, responsibility = tagged_law(f.phi, f.y, 3, f.sigma2, candidates)
        states, posterior = exact_posterior(f.phi, f.y, 3, f.sigma2, "iid")
        means = posterior @ states
        omitted = 1 - means[candidates].sum() / 3
        excess = posterior @ (3 - (states > 0).sum(1)) / 3
        gain = max(posterior @ np.minimum(states, a).sum(1) for a in states)
        rng = np.random.default_rng(92632)
        for strength in (.01, .1, .5, 2.):
            approximate = softmax(np.log(stationary) + strength * rng.normal(size=len(stationary)))
            chosen = np.array(candidates)[np.argsort(-(approximate @ responsibility))[:3]]
            action = np.bincount(chosen, minlength=16)
            regret = (gain - posterior @ np.minimum(states, action).sum(1)) / 3
            tv = np.abs(approximate - stationary).sum() / 2
            self.assertLessEqual(regret, excess + omitted + 2 * (1 - omitted) * tv + 1e-14)

    def test_marginalization_does_not_remove_three_word_mode_barrier(self):
        phi = triangle_code()
        slots, logg, _, _ = tagged_law(phi, np.zeros(2), 3, .1, list(range(6)))
        at_zero = np.max(logg, axis=1) > -1e-12
        self.assertEqual(at_zero.sum(), 12)
        first = (slots < 3).all(1) & at_zero
        second = (slots >= 3).all(1) & at_zero
        self.assertEqual(first.sum(), 6)
        self.assertEqual(second.sum(), 6)
        proposal = slot_proposal(slots, 6)
        self.assertEqual(proposal[np.ix_(first, second)].sum(), 0.)
        gaps = []
        for variance in (.1, .03, .01):
            _, logg, stationary, _ = tagged_law(phi, np.zeros(2), 3, variance, list(range(6)))
            collapsed, refreshed = tagged_kernels(logg, proposal)
            gap = lazy_gap(collapsed, stationary)
            mass = stationary[first].sum()
            escape = (stationary[first] @ collapsed[np.ix_(first, ~first)].sum(1)) / (2 * mass)
            self.assertLessEqual(gap, escape / (1 - mass) + 2e-13)
            self.assertGreaterEqual(gap, lazy_gap(refreshed, stationary) - 2e-13)
            gaps.append(gap)
        self.assertLess(gaps[-1], gaps[0] / 1000)


def tagged_audit():
    reference.PolarPosteriorTests.setUpClass()
    f = reference.PolarPosteriorTests
    records = []
    for variance, seed in itertools.product((.05, .3, 1.), range(4)):
        rng = np.random.default_rng(9100 + seed)
        truth = rng.integers(16, size=3)
        y = f.phi[:, truth].sum(1) + math.sqrt(variance) * rng.normal(size=12)
        states, posterior = exact_posterior(f.phi, y, 3, variance, "iid")
        means = posterior @ states
        for candidates in (list(range(16)), list(range(0, 16, 2))):
            slots, logg, stationary, responsibility = tagged_law(f.phi, y, 3, variance, candidates)
            recovered = stationary @ responsibility
            error = float(np.max(abs(recovered - means[candidates] / means[candidates].sum())))
            assert error < 1e-12
            collapsed, refreshed = tagged_kernels(logg, slot_proposal(slots, 16))
            difference = collapsed - refreshed
            np.fill_diagonal(difference, 0.)
            assert difference.min() > -1e-13
            corrected_logg, corrected, in_set = tagged_count_law(slots, logg, candidates)
            corrected_kernel, corrected_refreshed = tagged_kernels(corrected_logg, slot_proposal(slots, 16))
            hit = states[:, candidates].sum(1) > 0
            missing = float(posterior @ ~hit)
            expected_tails = np.array([(posterior * hit) @ (states >= j) / (1 - missing) for j in (1, 2, 3)])
            actual_tails = tagged_tails(slots, corrected, responsibility, candidates, 16)
            tail_error = float(np.max(abs(actual_tails - expected_tails)))
            assert tail_error < 1e-12
            records.append({"variance": variance, "rng_seed": 9100 + seed, "truth": truth.tolist(), "candidates": candidates,
                            "nuisance_states": len(slots), "mean_identity_error": error,
                            "omitted_mean_mass": float(1 - means[candidates].sum() / 3),
                            "collapsed_move_probability": float(stationary @ (1 - collapsed.diagonal())),
                            "refreshed_move_probability": float(stationary @ (1 - refreshed.diagonal())),
                            "collapsed_lazy_gap": lazy_gap(collapsed, stationary),
                            "refreshed_lazy_gap": lazy_gap(refreshed, stationary),
                            "posterior_no_candidate_probability": missing,
                            "reciprocal_count_acceptance": float(stationary @ (1 / in_set)),
                            "corrected_count_tail_error": tail_error,
                            "corrected_collapsed_move_probability": float(corrected @ (1 - corrected_kernel.diagonal())),
                            "corrected_refreshed_move_probability": float(corrected @ (1 - corrected_refreshed.diagonal())),
                            "corrected_collapsed_lazy_gap": lazy_gap(corrected_kernel, corrected),
                            "corrected_refreshed_lazy_gap": lazy_gap(corrected_refreshed, corrected),
                            "largest_transition_gain": float(difference.max())})
    barrier = []
    phi = triangle_code()
    for variance in (.3, .1, .03, .01):
        slots, logg, stationary, _ = tagged_law(phi, np.zeros(2), 3, variance, list(range(6)))
        collapsed, refreshed = tagged_kernels(logg, slot_proposal(slots, 6))
        first = (slots < 3).all(1) & (np.max(logg, axis=1) > -1e-12)
        mass = stationary[first].sum()
        escape = (stationary[first] @ collapsed[np.ix_(first, ~first)].sum(1)) / (2 * mass)
        barrier.append({"variance": variance, "collapsed_lazy_gap": lazy_gap(collapsed, stationary),
                        "refreshed_lazy_gap": lazy_gap(refreshed, stationary), "first_mode_mass": float(mass),
                        "cut_gap_upper_bound": float(escape / (1 - mass))})
    return {"scope": "Exact tagged-slot comparison/count laws and matched transition matrices; no receiver or mixing guarantee",
            "fixture": {"B": 4, "P": 4, "b": 2, "Nc": 8, "crc_bits": 4, "n": 12, "K": 3, "placement_seed": 3217},
            "phi_sha256": hashlib.sha256(f.phi.tobytes()).hexdigest(), "records": records, "triangle_barrier": barrier,
            "spectral_gap_numerical_resolution": 2e-12,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "dependency_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in map(Path, (
                "uv.lock", "tests/polar_posterior_test.py", "framework/polar_tractable.py", "baselines/odma_polar.py",
                "baselines/polar.py", "benchmarks/polar_energy_geometry.py"))}}


def audit():
    reference.PolarPosteriorTests.setUpClass()
    f = reference.PolarPosteriorTests
    model = PolarModel(f.base.polar, f.base.positions, np.sqrt(f.energy), f.base.n)
    signals, log_prior = future_bank(f.phi, 2)
    records = []
    for variance, seed in itertools.product((.05, .3, 1.), range(4)):
        rng = np.random.default_rng(9100 + seed)
        truth = rng.integers(16, size=3)
        y = f.phi[:, truth].sum(1) + math.sqrt(variance) * rng.normal(size=12)
        scores = np.array([log_evidence(signals, log_prior, y - x, variance) for x in f.phi.T])
        selected = set(np.argsort(-scores)[:3].tolist())
        errors, wrong, certified, boundary_wrong = [], 0, 0, 0
        boundary_certified, range_certified, character_certified = 0, 0, 0
        for u, v in itertools.combinations(range(16), 2):
            result = midpoint_contrast(signals, log_prior, y, f.phi[:, u], f.phi[:, v], variance)
            assert abs(result["exact"] - result["linear"] - result["odd"]) < 1e-10
            bound = min(result["cubic_bound"], result["span_bound"])
            assert abs(result["odd"]) <= bound + 1e-10
            errors.append(abs(result["odd"]))
            reversal = result["exact"] * result["linear"] < -1e-12
            boundary = (u in selected) != (v in selected)
            certified_sign = abs(result["linear"]) > bound + 1e-10
            character_bound = character_projection_span(model, f.phi[:, u] - f.phi[:, v], 2) ** 3 / (96 * variance ** 3)
            assert result["span_bound"] <= character_bound + 1e-10
            if certified_sign:
                assert result["exact"] * result["linear"] > 0
            wrong += int(reversal)
            boundary_wrong += int(reversal and boundary)
            certified += int(certified_sign)
            boundary_certified += int(certified_sign and boundary)
            range_certified += int(abs(result["linear"]) > result["span_bound"] + 1e-10)
            character_certified += int(abs(result["linear"]) > character_bound + 1e-10)
        records.append({"variance": variance, "rng_seed": 9100 + seed, "truth": truth.tolist(),
                        "pairs": 120, "boundary_pairs": 39,
                        "midpoint_sign_reversals": wrong, "boundary_sign_reversals": boundary_wrong,
                        "certified_signs": certified, "boundary_certified_signs": boundary_certified,
                        "range_only_certified_signs": range_certified, "character_bound_certified_signs": character_certified,
                        "max_log_contrast_error": max(errors),
                        "future_states_per_query": len(signals), "midpoint_queries": 120})
    counterexample = []
    for phi in reflected_codes():
        bank, prior = future_bank(phi, 1)
        counterexample.append(midpoint_contrast(bank, prior, np.zeros(3), phi[:, 0], phi[:, 1], .3))
    return {"scope": "Exact IID tiny balanced polar mechanism audit; oracle conditional means, no receiver or PUPE curve",
            "fixture": {"B": 4, "P": 4, "b": 2, "Nc": 8, "crc_bits": 4, "n": 12, "K": 3, "placement_seed": 3217},
            "phi_sha256": hashlib.sha256(f.phi.tobytes()).hexdigest(), "records": records,
            "same_moments_unit_waveform_counterexample": counterexample,
            "dependency_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in map(Path, (
                "uv.lock", "tests/polar_posterior_test.py", "framework/polar_tractable.py", "baselines/odma_polar.py",
                "baselines/polar.py", "benchmarks/polar_energy_geometry.py"))},
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=("midpoint", "tagged"), default="midpoint")
    args = parser.parse_args()
    snapshot = args.output.with_suffix(".py")
    if args.output.exists() or snapshot.exists():
        raise FileExistsError(args.output)
    result = tagged_audit() if args.study == "tagged" else audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(Path(__file__).read_bytes())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
