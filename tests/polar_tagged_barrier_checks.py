"""Exact local-flow discriminator for tagged marginalization; explicit alphabet is diagnostic-only."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import unittest

import numpy as np
from scipy.special import logsumexp, softmax

from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel
from tests.polar_decision_contrast_checks import tagged_count_law, tagged_kernels, tagged_law, tagged_tails, slot_proposal, triangle_code


def edge_acceptances(current, proposed, log_reverse):
    """Integrate both MH tests exactly; proposed rows are alternative nuisance states."""
    normalizer = logsumexp(current)
    forward = np.exp(current - normalizer)
    # Since forward sums to one, clipping each backward component at one preserves both MH tests.
    backward = np.exp(np.minimum(0., proposed + np.asarray(log_reverse)[..., None] - normalizer))
    marginal = np.minimum(1., backward.sum(axis=-1))
    refreshed = np.minimum(forward, backward).sum(axis=-1)
    cancellation = .5 * (np.abs(forward - backward).sum(axis=-1) - np.abs(1 - backward.sum(axis=-1)))
    return marginal, refreshed, cancellation


def anchor_flows(phi, y, anchor, candidates, variance, defensive=.1, progress=False):
    """All one-slot exits from all permutations of the anchor-minus-one-word states.

    Assumes a distinct K-word anchor contained in C and unit-energy columns. The fixed independence
    word proposal is (1-defensive)*Uniform(C)+defensive*Uniform(full alphabet). Aggregation over
    nuisance permutations is exact for this proposal. This reference deliberately scans the full M.
    """
    anchor, candidates = np.asarray(anchor, dtype=int), np.asarray(candidates, dtype=int)
    k, m, size = len(anchor), phi.shape[1], len(candidates)
    if k < 2 or len(set(anchor)) != k or len(set(candidates)) != size or not set(anchor) <= set(candidates):
        raise ValueError("Require distinct K>=2 anchor words contained in the fixed candidate set")
    if not 0 < defensive <= 1 or variance <= 0:
        raise ValueError("Require positive variance and a full-support defensive proposal")
    np.testing.assert_allclose(np.square(phi).sum(0), 1., atol=1e-12, rtol=0)
    in_set = np.zeros(m, dtype=bool)
    in_set[candidates] = True
    wordq = np.full(m, defensive / m)
    wordq[candidates] += (1 - defensive) / size
    residual = y - phi[:, anchor].sum(1)
    base_score = -residual @ residual / (2 * variance)
    gram = phi[:, candidates].T @ phi
    lookup = {int(w): j for j, w in enumerate(candidates)}
    anchor_gram = gram[[lookup[int(w)] for w in anchor]]
    projection = residual @ phi
    # Scores are relative to the physical anchor likelihood; the omitted IID prior is constant.
    current = []
    for i, word in enumerate(anchor):
        current.append((projection[candidates] + anchor_gram[i, candidates] - 1 - projection[word]) / variance
                       - math.log(k))
    current = np.array(current)
    mass = logsumexp(current, axis=1)
    weights = softmax(mass)
    flows = {name: np.zeros((k, 3)) for name in ("marginal", "refreshed")}
    max_cancellation_error = max_ordering_error = 0.
    log_reverse = np.log(wordq[anchor[0]]) - np.log(wordq)
    # b_C+1 is K for a candidate replacement and K-1 for an outside-C replacement.
    correction = np.log(k - 1 + in_set.astype(int))
    for i, j in itertools.combinations(range(k), 2):
        left, right = anchor[i], anchor[j]
        center_projection = projection + anchor_gram[i] + anchor_gram[j]
        offset = 2 + 2 * anchor_gram[i, right] + 2 * (projection[left] + projection[right])
        proposed = ((center_projection[:, None] + center_projection[candidates][None, :] - 1 - gram.T
                     - offset / 2) / variance - correction[:, None])
        for omitted, replaced in ((i, j), (j, i)):
            marginal, refreshed, cancellation = edge_acceptances(current[omitted], proposed, log_reverse)
            max_cancellation_error = max(max_cancellation_error, float(np.max(abs(marginal-refreshed-cancellation))))
            max_ordering_error = max(max_ordering_error, float(np.max(refreshed-marginal)))
            for name, acceptance in (("marginal", marginal), ("refreshed", refreshed)):
                flow = wordq * acceptance / (k - 1)
                same, rotation = flow[anchor[replaced]], flow[anchor[omitted]]
                outside = flow.copy()
                outside[[anchor[replaced], anchor[omitted]]] = 0
                flows[name][omitted] += (same, rotation, outside.sum())
        if progress and (i * (2 * k - i - 1) // 2 + j - i) % 50 == 0:
            print(json.dumps({"old_pairs_processed": i * (2 * k - i - 1) // 2 + j - i}), flush=True)
    records = []
    for i, word in enumerate(anchor):
        records.append({"omitted_word": int(word), "conditional_fiber_weight": float(weights[i]),
                        "anchor_completion_probability": float(np.exp(current[i, lookup[int(word)]] - mass[i])),
                        **{name: dict(zip(("accepted_self", "rotation", "exit"), map(float, values[i])))
                           for name, values in flows.items()}})
    return {"rows": records, "averages": {name: dict(zip(("accepted_self", "rotation", "exit"),
                                                         map(float, weights @ values))) for name, values in flows.items()},
            "log_fiber_mass_over_anchor_component": float(logsumexp(mass)),
            "anchor_log_likelihood": float(base_score),
            "max_cancellation_identity_error": max_cancellation_error, "max_ordering_violation": max_ordering_error,
            "work": {"old_pairs": math.comb(k, 2), "replacement_words_per_slot": m,
                     "candidate_factors_per_pair": m * size, "pair_candidate_factors": math.comb(k, 2) * m * size,
                     "directed_nonself_nuisance_edges": k * (k - 1) * (m - 1), "gram_bytes": gram.nbytes}}


class TaggedBarrierTests(unittest.TestCase):
    def test_flow_cancellation_including_asymmetric_proposals(self):
        rng = np.random.default_rng(174)
        for _ in range(20):
            current, proposed = rng.normal(size=5), rng.normal(size=(7, 5))
            ratio = rng.normal(size=7)
            marginal, refreshed, cancellation = edge_acceptances(current, proposed, ratio)
            np.testing.assert_allclose(marginal - refreshed, cancellation, atol=1e-13)
            self.assertTrue(np.all(marginal + 1e-14 >= refreshed))

    def test_aggregated_fiber_against_independent_ordered_matrices(self):
        phi, y, anchor = triangle_code(), np.array([.1, -.1]), [0, 1, 2]
        for candidates in ([0, 1, 2], list(range(6))):
            result = anchor_flows(phi, y, anchor, candidates, .3)
            slots, logg, _, _ = tagged_law(phi, y, 3, .3, candidates)
            logg, stationary, _ = tagged_count_law(slots, logg, candidates)
            wordq = np.full(6, .1 / 6)
            wordq[candidates] += .9 / len(candidates)
            kernels = tagged_kernels(logg, slot_proposal(slots, 6, wordq))
            inside = np.array([len(set(u)) == 2 and set(u) <= set(anchor) for u in slots])
            conditional = stationary[inside] / stationary[inside].sum()
            for name, kernel in zip(("marginal", "refreshed"), kernels):
                exit_flow = conditional @ kernel[np.ix_(inside, ~inside)].sum(1)
                internal = kernel[np.ix_(inside, inside)].copy()
                np.fill_diagonal(internal, 0.)
                self.assertAlmostEqual(result["averages"][name]["exit"], exit_flow, places=13)
                self.assertAlmostEqual(result["averages"][name]["rotation"], conditional @ internal.sum(1), places=13)

    def test_zero_noise_rotations_are_not_exits(self):
        result = anchor_flows(triangle_code(), np.zeros(2), [0, 1, 2], list(range(6)), .003)
        self.assertAlmostEqual(result["averages"]["marginal"]["rotation"], 1 / 6, places=12)
        self.assertLess(result["averages"]["marginal"]["exit"], 1e-18)
        self.assertLess(result["averages"]["refreshed"]["rotation"], 1e-18)

    def test_count_component_witness_includes_repeated_words(self):
        phi, y, candidates = triangle_code(), np.array([.1, -.1]), [0, 1, 2]
        slots, logg, _, _ = tagged_law(phi, y, 3, .3, candidates)
        corrected, _, _ = tagged_count_law(slots, logg, candidates)
        for words in ([0, 1, 2], [0, 0, 3], [0, 0, 0]):
            target = Counter(words)
            terms = [corrected[i, j] for i, u in enumerate(slots) for j, c in enumerate(candidates)
                     if Counter([*u, c]) == target]
            likelihood = -np.square(y - phi[:, words].sum(1)).sum() / .6
            expected = likelihood + math.lgamma(3) - sum(math.lgamma(n + 1) for n in target.values())
            self.assertAlmostEqual(logsumexp(terms), expected, places=13)

    def test_any_confined_mixture_keeps_anchor_count_action(self):
        slots, _, _, responsibility = tagged_law(triangle_code(), np.zeros(2), 3, .01, list(range(6)))
        inside = np.array([len(set(u)) == 2 and set(u) <= {0, 1, 2} for u in slots])
        rng = np.random.default_rng(184)
        for _ in range(20):
            weights = np.zeros(len(slots))
            weights[inside] = rng.dirichlet(np.ones(inside.sum()))
            tails = tagged_tails(slots, weights, responsibility, list(range(6)), 6)
            chosen = np.argsort(-tails.ravel())[:3]
            np.testing.assert_array_equal(np.sort(chosen), [0, 1, 2])


def hard_frame_audit(out):
    out.mkdir(parents=True, exist_ok=False)
    root = Path("jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s3202")
    panel = Path("jobs/037_polar_tractable/results_discovery_2026-11-01/matched")
    rows = [json.loads(line) for line in (panel / "frames.jsonl").read_text().splitlines()]
    row = next(r for r in rows if (r["seed"], r["snr"], r["frame"], r["arm"]) == (3202, 4, 2, "ranked_W32"))
    # Both choices are archived receiver outputs, before inspecting transmitted words in this audit.
    candidates, anchor = row["meta"]["candidate_ids"], row["meta"]["retained_states"][0]
    paths = [Path(__file__), Path("uv.lock"), Path("framework/polar_tractable.py"), Path("baselines/polar.py"),
             Path("tests/polar_decision_contrast_checks.py"), root / "encoder.npz", root / "inputs/iid_K26_EbN04.npz",
             panel / "frames.jsonl", panel / "manifest.json", panel / "diagnostic_source.py"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    manifest = {"scope": "Exact local-flow oracle on one previously selected hard frame; no finite-chain or PUPE result",
                "seed": 3202, "snr_db": 4, "frame": 2, "B": 14, "K": 26, "encoder": "original balanced",
                "candidates": candidates, "anchor": anchor, "candidate_rule": "all cached words in archived ranked_W32 run",
                "anchor_rule": "first retained full state of the same archived run; no new optimization",
                "proposal": ".9 uniform C + .1 uniform full alphabet; uniformly chosen nuisance slot",
                "candidate_construction_work": row["meta"]["work"], "archived_receiver_seconds": row["seconds"],
                "source_and_input_sha256": hashes}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "diagnostic_source.py").write_bytes(Path(__file__).read_bytes())
    with np.load(root / "encoder.npz") as z:
        phi = z["phi"]
        model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
    np.testing.assert_allclose(np.stack([model.waveform(w) for w in candidates], axis=1), phi[:, candidates], atol=0, rtol=0)
    with np.load(root / "inputs/iid_K26_EbN04.npz") as z:
        y, variance = z["y"][2], float(z["noise_var"])
        truth = list(map(int, z["message_ids"][2]))
    if hashlib.sha256(y.tobytes()).hexdigest() != row["input_sha256"]:
        raise ValueError("Archived observation hash mismatch")
    start = time.perf_counter()
    result = anchor_flows(phi, y, anchor, candidates, variance, progress=True)
    result["diagnostic_seconds"] = time.perf_counter() - start
    truth_loglik = -np.square(y - phi[:, truth].sum(1)).sum() / (2 * variance)
    if not set(truth) & set(candidates) or sum((Counter(truth) - Counter(anchor)).values()) < 2:
        raise ValueError("Disjoint truth-component witness does not apply")
    log_witness_ratio = float(truth_loglik - result["anchor_log_likelihood"])
    log_count_ratio = log_witness_ratio - sum(math.lgamma(n + 1) for n in Counter(truth).values())
    mass_upper = math.exp(-float(np.logaddexp(0., log_count_ratio - result["log_fiber_mass_over_anchor_component"])))
    result["diagnostic_truth_labels"] = {"candidate_hits": len(set(truth) & set(candidates)),
        "candidate_hit_copies": sum(n for w, n in Counter(truth).items() if w in candidates),
        "anchor_wrong_copies": 26 - sum((Counter(anchor) & Counter(truth)).values()),
        "truth_over_anchor_log_likelihood": log_witness_ratio, "truth_over_anchor_log_count_weight": log_count_ratio,
        "nuisance_fiber_posterior_mass_upper": mass_upper,
        "lazy_gap_upper": {name: values["exit"] / (2 * (1 - mass_upper))
                           for name, values in result["averages"].items()}}
    result["input_sha256"] = row["input_sha256"]
    minimum_completion = min(r["anchor_completion_probability"] for r in result["rows"])
    result["confined_readout"] = {"minimum_anchor_completion": minimum_completion,
        "anchor_is_unique_count_action_for_any_confined_mixture": minimum_completion > .5,
        "outside_sample_weight_necessary_to_change_action_bound": max(0., 1 - .5 / minimum_completion)}
    result["first_exit_time_lower_from_any_fiber_state"] = {
        name: 1 / max(r[name]["exit"] for r in result["rows"]) for name in ("marginal", "refreshed")}
    if hashes != {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise RuntimeError("Source/input changed during audit")
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    hard_frame_audit(parser.parse_args().out)
