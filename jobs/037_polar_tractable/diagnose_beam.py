"""Focused continuation, beam/screen and MH controls; no new decoder family or campaign runtime."""

import argparse
from collections import Counter
import hashlib
import heapq
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode
from benchmarks.polar_decoders import source_hashes, write_json
from framework.polar_tractable import (ListProposal, PolarModel, PolarScenario, Work, candidates, metadata,
                                      bits, integer, independent, sparse_readout)
from tests.polar_sum_geometry_checks import basis, null_basis


def character_bound(model, residual):
    h = model.amplitudes * residual[model.positions]
    score = np.zeros(model.p)
    for key, indices in model.groups.items():
        coefficient = h[:, indices].sum(1)
        score += coefficient if key == 0 else np.abs(coefficient)
    return score


def split_characters(coefficients, bit, value):
    """Restrict one payload bit and regroup equal remaining characters, including the signed constant."""
    result = {}
    mask = 1 << bit
    for key, coefficient in coefficients.items():
        new_key = key & ~mask
        result[new_key] = result.get(new_key, 0.) + coefficient * (-1 if value and key & mask else 1)
    return result


def coefficient_bound(coefficients):
    return coefficients.get(0, 0.) + sum(abs(c) for g, c in coefficients.items() if g)


def no_repeat_probability(probabilities, count):
    """Exact finite injective probability by positive elementary-symmetric recursion; explicit alphabet."""
    probabilities = np.asarray(probabilities, dtype=float)
    if count < 0 or not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Require nonnegative count and finite probabilities")
    if not np.isclose(probabilities.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError("Probabilities must sum to one")
    if count > len(probabilities):
        return 0.
    values = np.zeros(count+1)
    values[0] = 1.
    orders = np.arange(1, count+1)
    for probability in probabilities:
        values[1:] += orders*probability*values[:-1]
    return float(values[count])


def character_cell_interval(coefficients):
    """Jensen/chord log-partition bounds; independent nonzero characters integrate exactly."""
    constant = coefficients.get(0, 0.)
    active = {g:a for g,a in coefficients.items() if g and a != 0.}
    pivots = {}
    if all(independent(g, pivots) for g in active):
        exact = constant+sum(float(np.logaddexp(a, -a))-math.log(2) for a in active.values())
        return exact, exact, True
    radius = sum(abs(a) for a in active.values())
    return constant, constant+float(np.logaddexp(radius, -radius))-math.log(2), False


def character_partition_interval(model, theta, *, log_tolerance=.01, node_limit=50000):
    """Adaptive full-cover partition bounds, not top-word search or a moment oracle.

    Exact-arithmetic inequalities are evaluated in float64; no directed-rounding certificate is claimed.
    A cap returns the actual unfinished interval and its status, never an asserted tolerance.
    """
    if log_tolerance < 0 or node_limit < model.p:
        raise ValueError("Require nonnegative tolerance and a budget covering every pattern")
    roots = []
    for pattern in range(model.p):
        local = theta[model.positions[pattern]]*model.amplitudes[pattern]
        coefficients = {g:float(local[indices].sum()) for g,indices in model.groups.items()}
        lo, hi, exact = character_cell_interval(coefficients)
        roots.append((coefficients, -math.log(model.p), lo, hi, exact))
    shift = max(mass+hi for _,mass,_,hi,_ in roots)
    heap, terminal = [], []
    created = peak_nodes = peak_keys = 0
    current_keys = 0

    def insert(coefficients, mass, lo, hi, exact):
        nonlocal created, current_keys, peak_keys, peak_nodes
        created += 1
        lower, upper = math.exp(mass+lo-shift), math.exp(mass+hi-shift)
        if exact:
            terminal.append(lower)
        else:
            heapq.heappush(heap, (-(upper-lower), created, coefficients, mass, lower, upper))
            current_keys += len(coefficients)
            peak_keys = max(peak_keys, current_keys)
        peak_nodes = max(peak_nodes, len(heap))
        return lower, upper

    lower = upper = 0.
    for coefficients, mass, lo, hi, exact in roots:
        a,b = insert(coefficients, mass, lo, hi, exact)
        lower, upper = lower+a, upper+b
    splits = 0
    while heap and math.log(upper/lower) > log_tolerance and created+2 <= node_limit:
        _, _, coefficients, mass, a,b = heapq.heappop(heap)
        current_keys -= len(coefficients)
        bit = max(g.bit_length()-1 for g,value in coefficients.items() if g and value != 0.)
        lower, upper = lower-a, upper-b
        for value in (0, 1):
            child = split_characters(coefficients, bit, value)
            lo, hi, exact = character_cell_interval(child)
            a,b = insert(child, mass-math.log(2), lo, hi, exact)
            lower, upper = lower+a, upper+b
        splits += 1
    lower = math.fsum(terminal+[node[4] for node in heap])
    upper = math.fsum(terminal+[node[5] for node in heap])
    log_lower, log_upper = shift+math.log(lower), shift+math.log(upper)
    return {"log_lower":log_lower, "log_upper":log_upper, "log_width":log_upper-log_lower,
            "tolerance_met":log_upper-log_lower <= log_tolerance+1e-12,
            "nodes_created":created, "splits":splits, "exact_cells":len(terminal), "unresolved_cells":len(heap),
            "peak_frontier_nodes":peak_nodes, "peak_frontier_character_keys":peak_keys,
            "payload_words_enumerated":0, "scope":"partition only; float64 bounds; worst-case exponential refinement"}


def directional_cumulants(model, direction):
    """Exact uniform-prior central cumulants 2--4 by XOR convolution; no payload enumeration."""
    center = direction @ model.mean
    moments = np.zeros(3)
    peak = 0
    for pattern in range(model.p):
        local = direction[model.positions[pattern]]*model.amplitudes[pattern]
        coefficients = {g:float(local[indices].sum()) for g, indices in model.groups.items()}
        coefficients[0] = coefficients.get(0, 0.)-center
        squared = {}
        for g, a in coefficients.items():
            for key, b in coefficients.items():
                squared[g ^ key] = squared.get(g ^ key, 0.)+a*b
        moments += (squared.get(0, 0.), sum(a*coefficients.get(g, 0.) for g,a in squared.items()),
                    sum(a*a for a in squared.values()))
        peak = max(peak, len(squared))
    moments /= model.p
    return np.array([moments[0], moments[1], moments[2]-3*moments[0]**2]), peak


def ranked_children(s, work, states, width, *, node_limit=2000000, tolerance=1e-10):
    """Exact-arithmetic top-width guide search; float64 guard is tested, not an interval-arithmetic proof.

    Roots cover every parent/pattern; prefix leaves retain full messages and the count-factorial penalty.
    A node cap raises instead of silently returning an uncertified ranking. Worst-case work is exponential.
    """
    model, depth = work.model, len(states[0])
    remaining = s.k - depth - 1
    variance = s.noise_var + remaining / model.n
    keys = sorted(model.groups)
    root_coefficients, bases, heap, retained = [], [], [], {}
    serial, popped, leaves, peak = 0, 0, 0, 0
    for parent, words in enumerate(states):
        centered = s.y - sum((work.atom(w) for w in words), np.zeros(model.n)) - remaining * model.mean
        h = model.amplitudes * centered[model.positions] / variance
        coefficients = np.stack([h[:, model.groups[g]].sum(1) for g in keys], axis=1)
        root_coefficients.append(coefficients)
        orbit = math.lgamma(depth + 2) - sum(math.lgamma(c + 1) for c in Counter(words).values())
        bases.append(orbit - (centered @ centered + 1) / (2 * variance))
        upper = np.abs(coefficients).sum(1)
        if 0 in model.groups:
            upper += coefficients[:, keys.index(0)] - np.abs(coefficients[:, keys.index(0)])
        for pattern in range(model.p):
            heap.append((-(bases[-1] + upper[pattern]), serial, parent, pattern, model.b, 0, None))
            serial += 1
    heapq.heapify(heap)
    peak = len(heap)
    threshold = -np.inf
    while heap and -heap[0][0] >= threshold - tolerance:
        if popped >= node_limit:
            raise RuntimeError(f"Guide ranking unresolved after {node_limit} nodes at depth {depth + 1}")
        _, _, parent, pattern, free, payload, coefficients = heapq.heappop(heap)
        popped += 1
        if coefficients is None:
            coefficients = dict(zip(keys, root_coefficients[parent][pattern]))
        if free:
            for value in (0, 1):
                child_coefficients = split_characters(coefficients, free - 1, value)
                upper = bases[parent] + coefficient_bound(child_coefficients)
                if upper >= threshold - tolerance:
                    heapq.heappush(heap, (-upper, serial, parent, pattern, free - 1,
                                         payload | (value << (free - 1)), child_coefficients))
                    serial += 1
        else:
            leaves += 1
            word = (pattern << model.b) | payload
            child = tuple(sorted((*states[parent], word)))
            if child in retained:
                continue
            # Canonical summation makes duplicate children independent of their discovery parent.
            residual = s.y - sum((work.atom(w) for w in child), np.zeros(model.n)) - remaining * model.mean
            orbit = math.lgamma(depth + 2) - sum(math.lgamma(c + 1) for c in Counter(child).values())
            retained[child] = orbit - residual @ residual / (2 * variance)
            ordered = sorted(retained, key=lambda w: (-retained[w], w))[:width]
            retained = {w: retained[w] for w in ordered}
            if len(retained) == width:
                threshold = retained[ordered[-1]]
        peak = max(peak, len(heap))
    ordered = sorted(retained, key=lambda w: (-retained[w], w))
    frontier = -heap[0][0] if heap else None
    work.stats["beam_contexts"] += len(states)
    work.stats["patterns_scored"] += len(states) * model.p
    work.stats["prefix_nodes_popped"] += popped
    work.stats["prefix_nodes_created"] += serial
    work.stats["payload_leaves_scored"] += leaves
    work.stats["peak_frontier_nodes"] = max(work.stats["peak_frontier_nodes"], peak)
    work.stats["peak_root_coefficient_bytes"] = max(work.stats["peak_root_coefficient_bytes"],
                                                  sum(x.nbytes for x in root_coefficients))
    return ordered, np.array([retained[w] for w in ordered]), {
        "depth": depth + 1, "nodes_popped": popped, "leaves_scored": leaves, "peak_frontier_nodes": peak,
        "full_scan_children": len(states) * (1 << model.B), "threshold": float(threshold) if np.isfinite(threshold) else None,
        "frontier_upper": float(frontier) if frontier is not None else None, "tolerance": tolerance}


def ranked_run(scenario, *, width=32, node_limit=2000000, truth=None):
    """Complete IID count receiver using certified guide discovery and still-approximate beam retention."""
    if not isinstance(width, int) or width < 1 or not isinstance(node_limit, int) or node_limit < 1:
        raise ValueError("Require positive integer width and node_limit")
    work, states, trace = Work(scenario.model), [()], []
    for _ in range(scenario.k):
        states, scores, info = ranked_children(scenario, work, states, width, node_limit=node_limit)
        if truth is not None:
            target = Counter(map(int, truth))
            info["retained_compatible"] = sum(Counter(w) <= target for w in states)
        trace.append(info)
    counts, tails = sparse_readout(states, np.exp(scores - logsumexp(scores)), scenario.k)
    meta = metadata(work, tails, "physical_count_posterior_conditioned_on_guide_beam; omitted_mass_uncertified")
    meta.update(width=width, trace=trace, guide_ranking="complete within floating tolerance", retained_states=states,
                full_alphabet_scan=False, search_may_exhaust_alphabet=True,
                certificate="guide ranking only; no posterior mass or count-risk certificate")
    return counts, meta


class ScreenWork(Work):
    def __init__(self, model, screen):
        super().__init__(model)
        if screen not in ("raw", "character"):
            raise ValueError("Expected raw or character screen")
        self.screen = screen

    def patterns(self, residual, limit):
        if self.screen == "raw":
            return super().patterns(residual, limit)
        self.stats["patterns_scored"] += self.model.p
        return np.argsort(-character_bound(self.model, residual), kind="stable")[:min(limit, self.model.p)]


def log_nonself(log_probability):
    if log_probability >= 0:
        raise ValueError("The excluded state must have probability strictly below one")
    return math.log(-math.expm1(log_probability))


def draw_nonself(proposal, previous, rng):
    """Exact rejection conditioning. Expected draws <= 1/[defensive*(1-1/M)] for a one-slot list."""
    draws = 0
    while True:
        proposed = proposal.draw(rng)
        draws += 1
        if proposed != previous:
            return proposed, draws


def family_checks():
    rows = []
    for b, length in ((6, 32), (8, 32), (8, 64), (12, 64)):
        code = PolarCode(b, length, 8, 16)
        keys = [integer(row) for row in code.encode(np.eye(b, dtype=np.uint8)).T]
        failed = []
        for difference in range(1, 1 << b):
            fixed = [g for g in set(keys) if not (g & difference).bit_count() % 2]
            if len(basis(fixed)) < b - 1:
                failed.append(difference)
        witness = None
        if failed:
            d = failed[0]
            fixed = [g for g in set(keys) if not (g & d).bit_count() % 2]
            t = next(x for x in null_basis(fixed, b) if x != d)
            witness = [[0, d], [t, t ^ d]]
            pairs = np.array([[bits(v, b) for v in pair] for pair in witness])
            signals = (1 - 2 * code.encode(pairs).astype(int)).sum(1)
            np.testing.assert_array_equal(signals[0], signals[1])
        rows.append({"payload_bits": b, "polar_length": length, "crc_bits": 8, "generator_rank": len(basis(keys)),
                     "distinct_rows": len(set(keys)), "differences_checked": (1 << b) - 1,
                     "bad_pair_differences": failed, "directly_encoded_witness": witness,
                     "scope": "one supplied pattern, any positive energies; no full-system PUPE claim"})
    return rows


def run(scenario, *, width=32, patterns=8, screen="raw", truth=None, phi=None, samples=0, burn_in=64,
        exclude_self=False, seed=0):
    """Return sparse counts/meta. Truth and explicit phi are diagnostics only and never select proposals."""
    s, model = scenario, scenario.model
    work = ScreenWork(model, screen)
    truth = Counter(truth) if truth is not None else None
    states, score, trace = [()], np.zeros(1), []
    rng = np.random.default_rng(seed)
    for depth in range(s.k):
        children, generated_compatible, oracle = {}, 0, None
        remaining = s.k - depth - 1
        variance = s.noise_var + remaining / model.n
        for parent_index, words in enumerate(states):
            residual = s.y.copy()
            for w in words:
                residual -= work.atom(w)
            centered = residual - remaining * model.mean
            ids = candidates(work, centered, variance, patterns, 16, "basis", 1, 32)
            if not ids:
                raise AssertionError("A positive-budget basis list cannot be empty")
            if phi is not None and parent_index == 0:
                selected = set(map(int, work.patterns(centered, patterns)))
                exact = centered @ phi / variance
                for w, count in Counter(words).items():
                    exact[w] -= math.log(count + 1)
                top = np.argsort(-exact, kind="stable")[:width]
                screened = sum((int(w) >> model.b) not in selected for w in top)
                missing_basis = sum((int(w) >> model.b) in selected and int(w) not in ids for w in top)
                oracle = {"exact_top_children": len(top), "screen_misses": screened,
                          "within_screen_basis_misses": missing_basis,
                          "best_child_score_gap": float(exact.max() - exact[ids].max())}
                work.stats["diagnostic_explicit_word_scores"] += phi.shape[1]
            for w in ids:
                child = tuple(sorted((*words, w)))
                if child in children:
                    continue
                r = centered - work.atom(w)
                orbit = math.lgamma(depth + 2) - sum(math.lgamma(c + 1) for c in Counter(child).values())
                children[child] = orbit - r @ r / (2 * variance)
                if truth is not None:
                    generated_compatible += Counter(child) <= truth
            work.stats["beam_contexts"] += 1
        states = sorted(children, key=lambda w: (-children[w], w))[:width]
        score = np.array([children[w] for w in states])
        if truth is not None:
            compatible = sum(Counter(w) <= truth for w in states)
            contamination = min(depth + 1 - sum((Counter(w) & truth).values()) for w in states)
            trace.append({"depth": depth + 1, "generated_compatible": generated_compatible,
                          "retained_compatible": compatible, "minimum_wrong_copies_in_one_state": contamination,
                          "best_parent_oracle": oracle})
    first = next((r["depth"] for r in trace if not r["retained_compatible"]), None)
    if samples:
        words = list(states[0])
        residual = s.y - sum((work.atom(w) for w in words), np.zeros(model.n))
        draws = []
        for step in range(burn_in + samples):
            slot = int(rng.choice(s.k))
            previous = (words[slot],)
            outside = residual + work.atom(previous[0])
            proposal = ListProposal(work, outside, s.noise_var, patterns, 16, .1)
            if exclude_self:
                proposed, attempts = draw_nonself(proposal, previous, rng)
            else:
                proposed, attempts = proposal.draw(rng), 1
            work.stats["proposal_draws"] += attempts
            work.stats["self_proposals"] += proposed == previous
            difference = proposal.logq(previous) - proposal.logq(proposed)
            if exclude_self:
                difference += log_nonself(proposal.logq(previous)) - log_nonself(proposal.logq(proposed))
            new_residual = outside - work.atom(proposed[0])
            difference += (residual @ residual - new_residual @ new_residual) / (2 * s.noise_var)
            if math.log(max(rng.random(), np.finfo(float).tiny)) < min(0., difference):
                work.stats["accepted_moves"] += 1
                work.stats["changed_moves"] += previous != proposed
                words[slot], residual = proposed[0], new_residual
            if step >= burn_in:
                draws.append(tuple(words))
        states, weight = draws, np.full(samples, 1 / samples)
    else:
        weight = np.exp(score - logsumexp(score))
    counts, tails = sparse_readout(states, weight, s.k)
    meta = metadata(work, tails, "diagnostic_beam_or_finite_MH; omitted_mass_and_mixing_uncertified")
    meta.update({"screen": screen, "width": width, "patterns": patterns, "trace": trace,
                 "first_no_truth_compatible_prefix": first, "exclude_self": exclude_self,
                 "samples": samples, "burn_in": burn_in if samples else 0,
                 "retained_states": states if not samples else None})
    return counts, meta


def pooled_run(scenario, *, width=32, patterns=8):
    """Two deterministic discovery screens, one exact physical count law on their unique final states."""
    arms = [run(scenario, width=width, patterns=patterns, screen=screen) for screen in ("raw", "character")]
    states = sorted({tuple(w) for _, meta in arms for w in meta["retained_states"]})
    work = Work(scenario.model)
    scores = []
    for words in states:
        residual = scenario.y-sum((work.atom(w) for w in words), np.zeros(scenario.model.n))
        scores.append(math.lgamma(scenario.k+1)-sum(math.lgamma(c+1) for c in Counter(words).values())
                      - residual @ residual/(2*scenario.noise_var))
    probability = np.exp(scores-logsumexp(scores))
    counts, tails = sparse_readout(states, probability, scenario.k)
    for _, meta in arms:
        work.stats.update(meta["work"])
    meta = metadata(work, tails, "physical_count_posterior_on_union_of_two_screen_beams; omitted_mass_uncertified")
    meta.update(width=width, patterns=patterns, retained_states=states,
                overlap_states=sum(len(m["retained_states"]) for _, m in arms)-len(states),
                component_counts=[sorted(c.items()) for c, _ in arms],
                component_work=[m["work"] for _, m in arms],
                component_cache_bytes=[m["cached_waveform_bytes"] for _, m in arms],
                certificate="exact conditional law on unique final multisets only")
    return counts, meta


def experiment(out, frames):
    if out.exists():
        raise FileExistsError(out)
    root = ROOT / "jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s3201"
    with np.load(root / "encoder.npz") as z:
        phi = z["phi"]
        model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
    archived = {}
    for line in (ROOT / "jobs/037_polar_tractable/results_tractable/B14_n256_balanced_iid_DEC-26_s3201/frames.jsonl").open():
        row = json.loads(line)
        if row["K"] == 26 and row["ebn0_db"] in (4, 10) and row["frame"] < frames:
            archived[row["ebn0_db"], row["frame"]] = row
    out.mkdir(parents=True)
    records = []
    for snr in (4, 10):
        with np.load(root / f"inputs/iid_K26_EbN0{snr}.npz") as z:
            ys, truths, variance = z["y"], z["message_ids"], float(z["noise_var"])
        for frame in range(frames):
            s = PolarScenario(model, ys[frame], 26, variance)
            reference = archived[snr, frame]
            variants = [("raw", 8, 32), ("character", 8, 32), ("character", 16, 32), ("character", 8, 64)]
            for screen, patterns, width in variants:
                counts, meta = run(s, screen=screen, patterns=patterns, width=width, truth=truths[frame], phi=phi)
                if screen == "raw" and width == 32:
                    assert sorted(counts.items()) == [tuple(v) for v in reference["counts"]]
                truth = Counter(map(int, truths[frame]))
                loss = 1 - sum((Counter(counts) & truth).values()) / 26
                record = {"snr": snr, "frame": frame, "counts": sorted(counts.items()), "pupe": loss,
                          "input_sha256": hashlib.sha256(s.y.tobytes()).hexdigest(), "meta": meta}
                records.append(record)
                print(json.dumps({"snr": snr, "frame": frame, "screen": screen, "patterns": patterns,
                                  "width": width, "pupe": loss, "first_lost": meta["first_no_truth_compatible_prefix"]}), flush=True)
            if snr == 10:
                for excluded in (False, True):
                    counts, meta = run(s, samples=64, exclude_self=excluded, seed=reference["meta"]["seed"])
                    loss = 1 - sum((Counter(counts) & truth).values()) / 26
                    records.append({"snr": snr, "frame": frame, "pupe": loss, "counts": sorted(counts.items()),
                                    "input_sha256": reference["input_sha256"], "meta": meta})
                    print(json.dumps({"snr": snr, "frame": frame, "excluded": excluded, "pupe": loss,
                                      "work": meta["work"]}), flush=True)
    write_json(out / "results.json", {"scope": "predeclared first frames, one seed; diagnostic only; explicit oracle charged",
                                      "source_sha256": source_hashes(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                      "records": records, "family_checks": family_checks()})


def discovery_experiment(out, frames, *, start_frame=0, seeds=(3202, 3203), arms=("raw8_W32", "character8_W32", "ranked_W32")):
    """Independent-of-pilot seeds; paired complete receivers, no diagnostic oracle in discovery."""
    out.mkdir(parents=True, exist_ok=False)
    sources = source_hashes()
    provenance = {"runtime": sources, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "B": 14, "n": 256, "K": 26, "seeds": list(seeds), "snrs": [4, 10],
                  "frames": list(range(start_frame, start_frame+frames)), "source": "iid", "loss": "multiset_matching_v2",
                  "arms": list(arms),
                  "scope": "targeted discovery control; no payload scaling or population ranking"}
    write_json(out / "manifest.json", provenance)
    (out / "diagnostic_source.py").write_bytes(Path(__file__).read_bytes())
    records = []
    for seed in provenance["seeds"]:
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}"
        with np.load(root / "encoder.npz") as z:
            model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
        archived = {}
        for name, folder in (("D2", "035_polar_decoders/results_all_decoders"),
                             ("ODMA", "035_polar_decoders/results_all_decoders"),
                             ("DEC-14", "036_polar_combinations/results_combinations"),
                             ("DEC-26", "037_polar_tractable/results_tractable"),
                             ("DEC-32", "037_polar_tractable/results_tractable")):
            path = ROOT / f"jobs/{folder}/B14_n256_balanced_iid_{name}_s{seed}/frames.jsonl"
            for line in path.open():
                row = json.loads(line)
                if row["K"] == 26 and row["ebn0_db"] in provenance["snrs"] and row["frame"] in provenance["frames"]:
                    archived[name, row["ebn0_db"], row["frame"]] = row
        for snr in provenance["snrs"]:
            path = root / f"inputs/iid_K26_EbN0{snr}.npz"
            with np.load(path) as z:
                ys, truths, variance = z["y"], z["message_ids"], float(z["noise_var"])
            for frame in provenance["frames"]:
                s = PolarScenario(model, ys[frame], 26, variance)
                truth = Counter(map(int, truths[frame]))
                input_hash = hashlib.sha256(s.y.tobytes()).hexdigest()
                controls = {}
                for name in ("D2", "ODMA", "DEC-14", "DEC-26", "DEC-32"):
                    row = archived[name, snr, frame]
                    if row["input_sha256"] != input_hash:
                        raise ValueError(f"Unpaired input for {name}/{seed}/{snr}/{frame}")
                    controls[name] = {"counts": row["counts"],
                                      "pupe": 1 - sum((Counter(dict(row["counts"])) & truth).values()) / 26}
                for arm in provenance["arms"]:
                    start = time.perf_counter()
                    if arm == "ranked_W32":
                        counts, meta = ranked_run(s, width=32, truth=truths[frame])
                        reference = "DEC-14"
                    else:
                        counts, meta = run(s, screen="raw" if arm == "raw8_W32" else "character", truth=truths[frame])
                        reference = "DEC-26" if arm == "raw8_W32" else None
                    seconds = time.perf_counter() - start
                    replay = None if reference is None else sorted(counts.items()) == [tuple(v) for v in controls[reference]["counts"]]
                    if replay is False:
                        raise AssertionError(f"Reference decision mismatch: {arm}/{seed}/{snr}/{frame}")
                    record = {"seed": seed, "snr": snr, "frame": frame, "arm": arm, "seconds": seconds,
                              "counts": sorted(counts.items()), "pupe": 1 - sum((Counter(counts) & truth).values()) / 26,
                              "input_sha256": input_hash, "reference_replayed": reference, "controls": controls, "meta": meta}
                    records.append(record)
                    with (out / "frames.jsonl").open("a") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                    print(json.dumps({k: record[k] for k in ("seed", "snr", "frame", "arm", "pupe", "seconds")}), flush=True)
    if source_hashes() != sources or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]:
        raise RuntimeError("Diagnostic sources changed during execution")
    write_json(out / "summary.json", {"status": "complete", "provenance": provenance, "records": len(records)})


def single_slot_optimum(phi, y, initial, variance, max_sweeps=100):
    """Explicit-alphabet likelihood diagnostic, not a count decoder or posterior sampler."""
    words, changes, queries = list(initial), 0, 0
    residual = y - phi[:, words].sum(1)
    for sweep in range(max_sweeps):
        changed = 0
        for slot, old in enumerate(words):
            outside = residual + phi[:, old]
            scores = outside @ phi / variance
            queries += len(scores)
            new = int(np.argmax(scores))
            if scores[new] - scores[old] > 1e-9:
                words[slot], residual = new, outside - phi[:, new]
                changed += 1
        changes += changed
        residual = y - phi[:, words].sum(1)
        if not changed:
            break
    else:
        raise RuntimeError("Single-slot diagnostic did not reach a checked local optimum")
    alternatives, escape = [], []
    for old in words:
        scores = (residual + phi[:, old]) @ phi / variance
        queries += len(scores)
        escape.append(float(-np.expm1(scores[old] - logsumexp(scores))))
        scores -= scores[old]
        scores[old] = -np.inf
        alternatives.append(float(scores.max()))
    return words, {"sweeps": sweep + 1, "changes": changes, "explicit_word_scores": queries,
                   "best_nonself_log_gain": max(alternatives), "mean_exact_gibbs_escape_probability": float(np.mean(escape))}


def prior_covariance(model):
    """Uniform-message covariance from equal polar characters, with no payload enumeration."""
    second = np.zeros((model.n, model.n))
    for p in range(model.p):
        for rows in model.groups.values():
            positions, amplitudes = model.positions[p, rows], model.amplitudes[p, rows]
            second[np.ix_(positions, positions)] += np.outer(amplitudes, amplitudes) / model.p
    return second - np.outer(model.mean, model.mean)


def continuation_logs(residuals, phi, mean, covariance, h, variance, *, discrete=0, batch_size=32, log_probabilities=None):
    """Explicit diagnostic: h IID future words, zero/one discrete and the rest moment-matched Gaussian.

    Retains the physical Gaussian normalization and exact one-word prior mass. No alphabet cost is hidden.
    """
    if h < 0 or discrete not in (0, 1) or discrete > h or variance <= 0:
        raise ValueError("Require h>=discrete in {0,1} and positive noise variance")
    residuals = np.atleast_2d(residuals)
    gaussian = h-discrete
    values, vectors = np.linalg.eigh(variance*np.eye(len(mean))+gaussian*covariance)
    if values.min() <= 0:
        raise FloatingPointError("Continuation covariance is not positive definite")
    normalization = .5*(len(mean)*math.log(variance)-np.log(values).sum())
    centered = (residuals-gaussian*mean) @ vectors / np.sqrt(values)
    if not discrete:
        return normalization-.5*np.square(centered).sum(1)
    atoms = (vectors.T @ phi)/np.sqrt(values[:, None])
    norm = np.square(atoms).sum(0)
    logp = np.full(phi.shape[1], -math.log(phi.shape[1])) if log_probabilities is None else np.asarray(log_probabilities)
    if logp.shape != (phi.shape[1],) or not np.isclose(logsumexp(logp), 0., atol=1e-10):
        raise ValueError("Require a normalized future-word law")
    logs = []
    for start in range(0, len(centered), batch_size):
        r = centered[start:start+batch_size]
        quadratic = np.square(r).sum(1)[:, None]+norm-2*r @ atoms
        logs.extend(normalization+logsumexp(-.5*quadratic+logp, axis=1))
    return np.asarray(logs)


def fitted_tilt(phi, residual, h, variance, *, max_iterations=200):
    """Exact explicit-alphabet partition optimization; reference only, not a changed source law."""
    from scipy.optimize import minimize
    n, m = phi.shape
    mean = phi.mean(1)
    covariance = phi @ phi.T/m-np.outer(mean, mean)
    initial = np.linalg.solve(variance*np.eye(n)+h*covariance, residual-h*mean)

    def objective(theta):
        score = theta @ phi
        logz = logsumexp(score)
        mu = phi @ np.exp(score-logz)
        return (h*(logz-math.log(m))-theta @ residual+.5*variance*(theta @ theta),
                h*mu+variance*theta-residual)

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter":max_iterations, "gtol":1e-8, "ftol":1e-13})
    theta = result.x
    score = theta @ phi
    logp = score-logsumexp(score)
    probability = np.exp(logp)
    mu = phi @ probability
    centered = phi-mu[:, None]
    covariance = (centered*probability) @ centered.T
    _, gradient = objective(theta)
    return {"theta":theta, "mean":mu, "covariance":covariance, "logp":logp,
            "log_mgf":float(logsumexp(score)-math.log(m)),
            "info":{"iterations":int(result.nit), "partition_evaluations":int(result.nfev)+2,
                    "optimizer_success":bool(result.success), "gradient_inf":float(np.max(abs(gradient))),
                    "tilted_effective_words":float(1/(probability @ probability))}}


def tilted_continuation(phi, residual, h, variance, *, max_iterations=200):
    """Report-9 change of measure, with Gaussian and one-discrete closures under the fitted law."""
    reference = fitted_tilt(phi, residual, h, variance, max_iterations=max_iterations)
    theta, mu, covariance, logp = (reference[k] for k in ("theta", "mean", "covariance", "logp"))
    shifted = residual-variance*theta
    loga = h*reference["log_mgf"]-theta @ residual+.5*variance*(theta @ theta)
    gaussian = loga+continuation_logs(shifted, phi, mu, covariance, h, variance)[0]
    one = loga+continuation_logs(shifted, phi, mu, covariance, h, variance, discrete=1, log_probabilities=logp)[0]
    lower = loga-(np.square(shifted-h*mu).sum()+h*np.trace(covariance))/(2*variance)
    return float(gaussian), float(one), {**reference["info"], "log_lower":float(lower), "log_upper":float(min(0., loga))}


def tilted_cut_audit(out, *, full_panel=False):
    """Only the hard frozen cut: can conditioning every future user's reference law change the contrast?"""
    source = out / "frames.jsonl"
    rows = list(map(json.loads, source.read_text().splitlines()))
    row = next(r for r in rows if r["seed"] == 3202 and r["frame"] == 2)
    stem = "tilted_full" if full_panel else "tilted"
    target = out / f"{stem}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    compatible = [c for c in row["candidates"] if c["compatible"]]
    competitors = sorted((c for c in row["candidates"] if not c["compatible"]), key=lambda c:-c["scores"][1])[:32]
    selected = row["candidates"] if full_panel else compatible+competitors
    provenance = {"runtime":source_hashes(), "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "frames_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                  "scope":("hard first-loss cut; all268 saved candidates; oracle diagnostic" if full_panel else
                           "hard first-loss cut; all17 compatible and top32 covariance-incompatible states; oracle diagnostic"),
                  "max_iterations":200, "source":"original balanced B14 K26 IID; no changed receiver information"}
    write_json(out / f"{stem}_manifest.json", provenance)
    (out / f"{stem}_source.py").write_bytes(Path(__file__).read_bytes())
    root = ROOT / "jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s3202"
    with np.load(root / "encoder.npz") as z:
        phi = z["phi"]
    with np.load(root / "inputs/iid_K26_EbN04.npz") as z:
        y, variance = z["y"][2], float(z["noise_var"])
    if hashlib.sha256(y.tobytes()).hexdigest() != row["input_sha256"]:
        raise ValueError("Tilted cut input mismatch")
    records = []
    for index, candidate in enumerate(selected):
        start = time.perf_counter()
        words = candidate["words"]
        residual = y-phi[:, words].sum(1)
        gaussian, one, info = tilted_continuation(phi, residual, row["h"], variance)
        orbit = math.lgamma(len(words)+1)-sum(math.lgamma(c+1) for c in Counter(words).values())
        record = {**candidate, "tilted_scores":[gaussian+orbit, one+orbit], "info":info,
                  "seconds":time.perf_counter()-start}
        records.append(record)
        with target.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        if not full_panel or index % 32 == 0:
            print(json.dumps({"index":index, "compatible":candidate["compatible"], "seconds":record["seconds"], **info}), flush=True)
    if source_hashes() != provenance["runtime"] or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]:
        raise RuntimeError("Sources changed during tilted-cut audit")
    write_json(out / f"{stem}_summary.json", {"status":"complete", "records":len(records), "provenance":provenance})


def partition_collision_audit(out):
    """Three fixed residual queries: tilted collisions and full-cover character partition work."""
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "jobs/037_polar_tractable/results_continuation_2026-11-02_checked"
    cut = next(r for line in (source / "frames.jsonl").read_text().splitlines()
               if (r := json.loads(line))["seed"] == 3202 and r["frame"] == 2)
    rows = [json.loads(line) for line in (source / "tilted_full.jsonl").read_text().splitlines()]
    selected = [("best_compatible", max((r for r in rows if r["compatible"]), key=lambda r:r["tilted_scores"][0])),
                ("best_incompatible", max((r for r in rows if not r["compatible"]), key=lambda r:r["tilted_scores"][0])),
                ("most_diffuse", max(rows, key=lambda r:r["info"]["tilted_effective_words"]))]
    root = ROOT / "jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s3202"
    files = [source / "frames.jsonl", source / "tilted_full.jsonl", root / "encoder.npz", root / "inputs/iid_K26_EbN04.npz"]
    provenance = {"runtime":source_hashes(), "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "input_hashes":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  "selection":[name for name,_ in selected], "log_tolerances":[1/cut["h"], .1/cut["h"]],
                  "node_limit":50000, "source":"original balanced B14 K26 IID, same inspected hard cut",
                  "scope":"oracle-selected diagnostic queries; explicit fitted tilt and collision reference; no receiver"}
    write_json(out / "manifest.json", provenance)
    (out / "diagnostic_source.py").write_bytes(Path(__file__).read_bytes())
    with np.load(root / "encoder.npz") as z:
        phi = z["phi"]
        model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
    with np.load(files[-1]) as z:
        y, variance = z["y"][2], float(z["noise_var"])
    if hashlib.sha256(y.tobytes()).hexdigest() != cut["input_sha256"]:
        raise ValueError("Partition/collision input mismatch")
    records = []
    for name,row in selected:
        residual = y-phi[:, row["words"]].sum(1)
        reference = fitted_tilt(phi, residual, cut["h"], variance)
        probability = np.exp(reference["logp"])
        pattern_probability = probability.reshape(model.p, -1).sum(1)
        start = time.perf_counter()
        distinct = no_repeat_probability(probability, cut["h"])
        record = {"selection":name, "words":row["words"], "compatible":row["compatible"], "h":cut["h"],
                  "tilt":reference["info"], "log_mgf":reference["log_mgf"], "repeat_probability":1-distinct,
                  "pattern_repeat_probability":1-no_repeat_probability(pattern_probability, cut["h"]),
                  "expected_equal_pairs":math.comb(cut["h"], 2)*float(probability @ probability),
                  "collision_dp_updates":len(probability)*cut["h"], "collision_dp_seconds":time.perf_counter()-start,
                  "partition_intervals":[]}
        for tolerance in provenance["log_tolerances"]:
            start = time.perf_counter()
            interval = character_partition_interval(model, reference["theta"], log_tolerance=tolerance)
            interval.update(seconds=time.perf_counter()-start, log_tolerance=tolerance,
                            exact_reference_log_mgf=reference["log_mgf"])
            if not interval["log_lower"]-1e-10 <= reference["log_mgf"] <= interval["log_upper"]+1e-10:
                raise AssertionError("Character partition interval missed explicit reference")
            record["partition_intervals"].append(interval)
        records.append(record)
        with (out / "queries.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps(record, allow_nan=False), flush=True)
    if source_hashes() != provenance["runtime"] or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]:
        raise RuntimeError("Sources changed during partition/collision audit")
    for p in files:
        if hashlib.sha256(p.read_bytes()).hexdigest() != provenance["input_hashes"][str(p.relative_to(ROOT))]:
            raise RuntimeError("Diagnostic input changed during audit")
    write_json(out / "summary.json", {"status":"complete", "records":len(records), "provenance":provenance})


def continuation_audit(out):
    """Oracle-labelled fixed-cut discriminator; no complete-receiver or nonenumerative claim."""
    from framework.polar_decoder_combinations import count_log_orbit
    from framework.polar_decoder_search import top_indices
    source = ROOT / "jobs/037_polar_tractable/results_discovery_2026-11-01/matched/retention.json"
    witnesses = json.loads(source.read_text())["records"]
    out.mkdir(parents=True, exist_ok=False)
    provenance = {"runtime": source_hashes(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "candidate_top": 256,
                  "scope": "four previously inspected failures; exact original beam at first lost truth-compatible cut",
                  "candidate_rule": "top256 isotropic children plus every truth-compatible child of the retained parents",
                  "arms": ["isotropic", "exact_covariance", "one_discrete_exact_covariance"],
                  "model": "original_balanced_B14_K26_n256_Nc32_CRC8_b6_IID_known_noise_count_loss"}
    write_json(out / "manifest.json", provenance)
    (out / "diagnostic_source.py").write_bytes(Path(__file__).read_bytes())
    records = []
    for witness in witnesses:
        seed, snr, frame = (witness[k] for k in ("seed", "snr", "frame"))
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}"
        with np.load(root / "encoder.npz") as z:
            phi = z["phi"]
            model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
        with np.load(root / f"inputs/iid_K26_EbN0{snr}.npz") as z:
            y, truth, variance = z["y"][frame], Counter(map(int, z["message_ids"][frame])), float(z["noise_var"])
        if hashlib.sha256(y.tobytes()).hexdigest() != witness["input_sha256"]:
            raise ValueError("Continuation input mismatch")
        width, words, queried = 32, np.empty((1, 0), dtype=int), 0
        cut = witness["first_lost"]
        for depth in range(1, cut+1):
            h = 26-depth
            residual = y-phi[:, words].sum(2).T-h*model.mean
            scores = -(np.square(residual).sum(1)[:, None]+1-2*residual @ phi)/(2*(variance+h/256))
            scores += count_log_orbit(words)[:, None]+math.log(depth)
            for i, parent in enumerate(words):
                for w, c in Counter(parent).items():
                    scores[i, w] -= math.log(c+1)
            queried += scores.size
            budget = 256 if depth == cut else width
            candidates = {}
            for i, parent in enumerate(words):
                ids = set(map(int, top_indices(scores[i], budget)))
                if depth == cut and Counter(parent) <= truth:
                    ids.update((truth-Counter(parent)).keys())
                for w in ids:
                    child = tuple(sorted((*parent, w)))
                    candidates[child] = float(scores[i, w])
            ordered = sorted(candidates, key=lambda w: (-candidates[w], w))
            if depth == cut:
                selected = set(ordered[:budget]) | {w for w in ordered if Counter(w) <= truth}
                panel = sorted(selected)
                if any(Counter(w) <= truth for w in ordered[:width]):
                    raise AssertionError("Frozen isotropic cut did not replay its loss")
                break
            words = np.array(ordered[:width])
        start = time.perf_counter()
        residuals = y-phi[:, np.asarray(panel)].sum(2).T
        orbit = count_log_orbit(np.asarray(panel))
        covariance = prior_covariance(model)
        isotropic = np.array([candidates[w] for w in panel])
        gaussian = orbit+continuation_logs(residuals, phi, model.mean, covariance, h, variance)
        refined = orbit+continuation_logs(residuals, phi, model.mean, covariance, h, variance, discrete=1)
        compatible = np.array([Counter(w) <= truth for w in panel])
        if not compatible.any():
            raise AssertionError("No surviving-parent compatible child for the discriminator")
        arms = {}
        for arm, score in zip(provenance["arms"], (isotropic, gaussian, refined)):
            order = np.argsort(-score, kind="stable")
            best = np.flatnonzero(compatible)[np.argmax(score[compatible])]
            wrong = np.sort(score[~compatible])[::-1]
            arms[arm] = {"best_compatible_rank": int(np.flatnonzero(order == best)[0])+1,
                         "retained_compatible_top32": int(compatible[order[:32]].sum()),
                         "best_compatible_minus_32nd_incompatible": float(score[best]-wrong[31])}
        record = {k:witness[k] for k in ("seed", "snr", "frame", "input_sha256")}
        record.update(cut=cut, h=h, candidate_count=len(panel), compatible_candidates=int(compatible.sum()),
                      replay_explicit_scores=queried, continuation_explicit_scores=len(panel)*phi.shape[1],
                      dictionary_bytes=phi.nbytes, partition_batch_bytes=32*phi.shape[1]*8,
                      diagnostic_seconds=time.perf_counter()-start, arms=arms,
                      candidates=[{"words":list(map(int, w)), "compatible":bool(c), "scores":[float(x) for x in row]}
                                  for w, c, row in zip(panel, compatible, np.stack((isotropic, gaussian, refined), axis=1))])
        records.append(record)
        with (out / "frames.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps({k:v for k,v in record.items() if k != "candidates"}), flush=True)
    if source_hashes() != provenance["runtime"] or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]:
        raise RuntimeError("Diagnostic sources changed during continuation audit")
    write_json(out / "summary.json", {"status":"complete", "records":len(records), "provenance":provenance})


def continuation_response_audit(out):
    """Evaluate the derived linear response and character cumulants on the saved diagnostic, without decoding."""
    source = out / "frames.jsonl"
    target = out / "response.json"
    if target.exists():
        raise FileExistsError(target)
    records = []
    for row in map(json.loads, source.read_text().splitlines()):
        scores = np.array([c["scores"] for c in row["candidates"]])
        response = 1+row["h"]*np.expm1(scores[:, 2]-scores[:, 1])
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{row['seed']}"
        with np.load(root / "encoder.npz") as z:
            phi = z["phi"]
            model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
        with np.load(root / f"inputs/iid_K26_EbN0{row['snr']}.npz") as z:
            y, variance = z["y"][row["frame"]], float(z["noise_var"])
        if hashlib.sha256(y.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("Response input mismatch")
        candidate = max((c for c in row["candidates"] if c["compatible"]), key=lambda c:c["scores"][1])
        residual = y-phi[:, candidate["words"]].sum(1)-row["h"]*model.mean
        direction = np.linalg.solve(variance*np.eye(model.n)+row["h"]*prior_covariance(model), residual)
        direction /= np.linalg.norm(direction)
        cumulants, peak = directional_cumulants(model, direction)
        explicit = direction @ (phi-model.mean[:, None])
        check = np.array([np.mean(explicit**2), np.mean(explicit**3),
                          np.mean(explicit**4)-3*np.mean(explicit**2)**2])
        np.testing.assert_allclose(cumulants, check, rtol=1e-10, atol=1e-14)
        records.append({"seed":row["seed"], "frame":row["frame"], "h":row["h"],
                        "nonpositive_linear_response":int(np.sum(response <= 0)), "candidates":len(response),
                        "linear_response_ratio_range":[float(response.min()), float(response.max())],
                        "direction":"normalized covariance-guide field at its best truth-compatible child; oracle diagnostic",
                        "word_cumulants_2_3_4":cumulants.tolist(), "peak_squared_character_keys":peak,
                        "explicit_check_max_error":float(np.max(np.abs(cumulants-check)))})
    variance, residual = .1, 6.
    gaussian = math.sqrt(variance/(variance+2))*math.exp(-residual**2/(2*(variance+2)))
    one = math.sqrt(variance/(variance+1))*sum(math.exp(-(residual-x)**2/(2*(variance+1))) for x in (-1,1))/2
    provenance = {"runtime":source_hashes(), "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "frames_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
    write_json(target, {"scope":"algebraic response diagnostic, not a decoder or posterior error certificate",
                        "provenance":provenance, "records":records,
                        "scalar_counterexample":{"h":2, "sigma2":variance, "residual":residual,
                                                  "gaussian":gaussian, "one_discrete":one, "linear":2*one-gaussian}})
    (out / "response_source.py").write_bytes(Path(__file__).read_bytes())
    print(json.dumps(records), flush=True)


def covariance_beam(scenario, phi, *, width=32, truth=None, reference=None):
    """Explicit-alphabet Gaussian continuation with exact prior covariance or one fixed tilted reference."""
    from framework.polar_decoder_combinations import count_log_orbit
    from framework.polar_decoder_search import top_indices
    if not isinstance(width, int) or width < 1:
        raise ValueError("Require a positive integer width")
    s, model = scenario, scenario.model
    n, m = phi.shape
    if n != model.n or m != 1 << model.B or not np.isfinite(phi).all():
        raise ValueError("Require the matching explicit finite alphabet")
    covariance = prior_covariance(model) if reference is None else reference["covariance"]
    mean = model.mean if reference is None else reference["mean"]
    theta = np.zeros(n) if reference is None else reference["theta"]
    eigenvalues, rotation = np.linalg.eigh(covariance)
    if eigenvalues[0] < -1e-12:
        raise ValueError("Prior covariance is not positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0.)
    transformed = rotation.T @ phi
    square = transformed * transformed
    tilted_linear = None if reference is None else theta @ phi
    words, signals, trace = np.empty((1, 0), dtype=int), np.zeros((1, n)), []
    generated, peak = 0, 0
    for depth in range(s.k):
        h = s.k - depth - 1
        inverse = 1 / (s.noise_var + h * eigenvalues)
        residual = (s.y - s.noise_var*theta - signals - h * mean) @ rotation
        quadratic = (residual * residual) @ inverse
        scores = (residual * inverse) @ transformed - .5 * ((inverse @ square)[None, :] + quadratic[:, None])
        if reference is not None:
            scores += (signals @ theta)[:, None]+tilted_linear[None, :]
        scores += count_log_orbit(words)[:, None] + math.log(depth + 1)
        for row, prefix in enumerate(words):
            ids, counts = np.unique(prefix, return_counts=True)
            scores[row, ids] -= np.log(counts + 1)
        generated += scores.size
        peak = max(peak, scores.nbytes)
        children = np.stack([top_indices(score, min(width, m)) for score in scores])
        parents, child = np.repeat(np.arange(len(words)), children.shape[1]), children.ravel()
        proposals = np.sort(np.column_stack((words[parents], child)), axis=1)
        unique, index = np.unique(proposals, axis=0, return_index=True)
        selected = top_indices(scores[parents[index], child[index]], min(width, len(unique)))
        words = unique[selected]
        signals = phi[:, words].sum(2).T
        info = {"depth": depth + 1, "retained_states": len(words)}
        if truth is not None:
            target = Counter(map(int, truth))
            info["retained_compatible"] = sum(Counter(w) <= target for w in words)
        trace.append(info)
    physical = count_log_orbit(words) - np.square(s.y - signals).sum(1) / (2 * s.noise_var)
    probabilities = np.exp(physical - logsumexp(physical))
    counts, tails = sparse_readout(words, probabilities, s.k)
    return counts, {"target": "physical_count_posterior_conditioned_on_covariance_guide_beam",
                    "guide": "prior_covariance" if reference is None else "fixed_root_tilt_covariance",
                    "tilt": None if reference is None else reference["info"],
                    "full_alphabet_scan": True, "certificate": "none; Gaussian continuation and truncated states",
                    "width": width, "trace": trace, "retained_states": words.tolist(), "tail_probabilities": tails,
                    "log_retained_weight": float(logsumexp(physical)), "eigenvalue_range": eigenvalues[[0, -1]].tolist(),
                    "covariance_isotropic_relative_frobenius": float(np.linalg.norm(covariance - np.eye(n)/n)*np.sqrt(n)),
                    "work": {"explicit_word_scores": generated, "covariance_eigendecompositions": 1,
                             "full_alphabet_rotations": 1, "per_depth_quadratic_tables": s.k,
                             "tilt_partition_word_scores":0 if reference is None else m*reference["info"]["partition_evaluations"],
                             "tilt_linear_word_scores":0 if reference is None else m},
                    "array_bytes": {"supplied_phi": phi.nbytes, "transformed_phi": transformed.nbytes,
                                    "squared_transformed_phi": square.nbytes, "peak_score_array": peak,
                                    "covariance_and_rotation": covariance.nbytes + rotation.nbytes}}


def covariance_experiment(out, *, tilted=False):
    """Reused 16-frame diagnostic panel; separate exact-prior-covariance and fixed-root-tilt controls."""
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "jobs/037_polar_tractable/results_discovery_2026-11-01/matched/frames.jsonl"
    rows = [r for line in source.read_text().splitlines() if (r := json.loads(line))["arm"] == "ranked_W32"]
    provenance = {"runtime": source_hashes(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "previous_panel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "scope": "same 16 diagnostic frames; explicit M control, not independent validation or scalable receiver",
                  "encoder": "original balanced", "source": "iid", "loss": "multiset_matching_v2",
                  "guide":"fixed_root_tilt_covariance" if tilted else "prior_covariance",
                  "frames": [{k: r[k] for k in ("seed", "snr", "frame", "input_sha256")} for r in rows]}
    write_json(out / "manifest.json", provenance)
    (out / "diagnostic_source.py").write_bytes(Path(__file__).read_bytes())
    records = []
    for row in rows:
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{row['seed']}"
        with np.load(root / "encoder.npz") as z:
            model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
            phi = z["phi"]
        with np.load(root / f"inputs/iid_K26_EbN0{row['snr']}.npz") as z:
            y, truth, variance = z["y"][row["frame"]], z["message_ids"][row["frame"]], float(z["noise_var"])
        if hashlib.sha256(y.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("Covariance input mismatch")
        start = time.perf_counter()
        reference = fitted_tilt(phi, y, 26, variance) if tilted else None
        counts, meta = covariance_beam(PolarScenario(model, y, 26, variance), phi, truth=truth, reference=reference)
        record = {k: row[k] for k in ("seed", "snr", "frame", "input_sha256", "controls")}
        record.update(seconds=time.perf_counter()-start, counts=sorted(counts.items()),
                      pupe=1-sum((Counter(counts) & Counter(map(int, truth))).values())/26,
                      isotropic_pupe=row["pupe"], meta=meta)
        records.append(record)
        with (out / "frames.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps({k: record[k] for k in ("seed", "snr", "frame", "pupe", "isotropic_pupe", "seconds")}), flush=True)
    if source_hashes() != provenance["runtime"] or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]:
        raise RuntimeError("Diagnostic source changed during covariance experiment")
    write_json(out / "summary.json", {"status": "complete", "records": len(records), "provenance": provenance})


def decision_audit(out):
    """Separate mean estimation from multiplicity readout on the saved matched panels."""
    target = out / "decisions.json"
    if target.exists():
        raise FileExistsError(target)
    (out / "decision_source.py").write_bytes(Path(__file__).read_bytes())
    previous = ROOT / "jobs/037_polar_tractable/results_discovery_2026-11-01/matched/frames.jsonl"
    records = []
    for path, arm in ((previous, "isotropic"), (out / "frames.jsonl", "covariance")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if arm == "isotropic" and row["arm"] != "ranked_W32":
                continue
            root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{row['seed']}"
            with np.load(root / "encoder.npz") as z:
                phi = z["phi"]
                model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
            with np.load(root / f"inputs/iid_K26_EbN0{row['snr']}.npz") as z:
                y, truth, variance = z["y"][row["frame"]], Counter(map(int, z["message_ids"][row["frame"]])), float(z["noise_var"])
            if hashlib.sha256(y.tobytes()).hexdigest() != row["input_sha256"]:
                raise ValueError("Decision-audit input mismatch")
            states = [tuple(w) for w in row["meta"]["retained_states"]]
            scores = np.array([math.lgamma(27)-sum(math.lgamma(c+1) for c in Counter(w).values())
                               - np.square(y-phi[:, w].sum(1)).sum()/(2*variance) for w in states])
            probability = np.exp(scores-logsumexp(scores))
            means = Counter()
            excess = 0.
            for w, p in zip(states, probability):
                for word, c in Counter(w).items():
                    means[word] += float(p*c)
                excess += float(p*(26-len(set(w))))
            selected = sorted(means, key=lambda w: (-means[w], w))[:26]
            if len(selected) < 26:
                raise ValueError("This diagnostic requires 26 available distinct mean candidates")
            selected_set = set(selected)
            exact_counts, tails = sparse_readout(states, probability, 26)
            if sorted(exact_counts.items()) != [tuple(x) for x in row["counts"]]:
                raise AssertionError("Saved posterior readout did not replay")
            utility = sum(p*len(set(w) & selected_set) for w, p in zip(states, probability))
            optimal = sum(p*sum((Counter(w) & Counter(exact_counts)).values()) for w, p in zip(states, probability))
            record = {k: row[k] for k in ("seed", "snr", "frame", "input_sha256")}
            record.update(arm=arm, tail_pupe=row["pupe"], mean_pupe=1-sum(truth[w] > 0 for w in selected)/26,
                          mean_action_equals_tail_action={w:1 for w in selected} == exact_counts,
                          restricted_mean_regret=float((optimal-utility)/26),
                          restricted_excess_copy_bound=excess/26)
            if arm == "covariance":
                # Report-9 first-factorial-moment Gaussian closure, queried explicitly over M.
                precision = np.linalg.inv(variance*np.eye(model.n)+25*prior_covariance(model))
                residual = y-25*model.mean
                logits = residual @ precision @ phi - .5*np.sum(phi*(precision @ phi), axis=0)
                chosen = np.argsort(-logits, kind="stable")[:26]
                record["prior_gaussian_mean_pupe"] = 1-sum(truth[int(w)] > 0 for w in chosen)/26
            records.append(record)
    write_json(target, {"scope": "restricted-law readout audit; full-M Gaussian mean control; no full-posterior certificate",
                        "runtime": source_hashes(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "inputs": {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (previous, out / "frames.jsonl")}, "records": records})


def pool_experiment(out):
    """Post-hoc explanation-diversity control against almost equal-context raw width64 on the 48-frame panel."""
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "jobs/037_polar_tractable/results_screen_validation_2026-11-02/frames.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    provenance = {"runtime": source_hashes(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "input_panel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "scope": "post-hoc two-screen retention versus raw width64; same 48 frames, not independent validation",
                  "encoder": "original balanced", "source": "iid", "loss": "multiset_matching_v2",
                  "arms": ["pooled_raw_character_W32", "raw_W64"],
                  "frames": [{k:r[k] for k in ("seed", "snr", "frame", "input_sha256")} for r in rows]}
    write_json(out / "manifest.json", provenance)
    (out / "diagnostic_source.py").write_bytes(Path(__file__).read_bytes())
    records = []
    for row in rows:
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{row['seed']}"
        with np.load(root / "encoder.npz") as z:
            model = PolarModel(PolarCode(6, 32, 8, 16), z["positions"], z["amplitudes"], 256)
        with np.load(root / f"inputs/iid_K26_EbN0{row['snr']}.npz") as z:
            s = PolarScenario(model, z["y"][row["frame"]], 26, float(z["noise_var"]))
            truth = Counter(map(int, z["message_ids"][row["frame"]]))
        if hashlib.sha256(s.y.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("Pool input mismatch")
        for arm in provenance["arms"]:
            start = time.perf_counter()
            counts, meta = pooled_run(s) if arm.startswith("pooled") else run(s, width=64, screen="raw")
            if arm.startswith("pooled"):
                expected = [row["controls"]["DEC-26"]["counts"], row["counts"]]
                if [[list(x) for x in c] for c in meta["component_counts"]] != expected:
                    raise AssertionError("Pooled component did not replay its archived decision")
            record = {k:row[k] for k in ("seed", "snr", "frame", "input_sha256")}
            record.update(arm=arm, seconds=time.perf_counter()-start, counts=sorted(counts.items()),
                          pupe=1-sum((Counter(counts) & truth).values())/26, meta=meta)
            records.append(record)
            with (out / "frames.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False)+"\n")
            print(json.dumps({k:record[k] for k in ("seed", "snr", "frame", "arm", "pupe", "seconds")}), flush=True)
    if source_hashes() != provenance["runtime"] or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]:
        raise RuntimeError("Diagnostic source changed during pooling experiment")
    write_json(out / "summary.json", {"status": "complete", "records": len(records), "provenance": provenance})


def retention_audit(out):
    """Audit failed ranked runs with an omitted truth witness and full-alphabet local optimization."""
    target = out / "retention.json"
    if target.exists():
        raise FileExistsError(target)
    rows = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
    result = []
    for row in rows:
        if row["arm"] != "ranked_W32" or row["pupe"] == 0:
            continue
        root = ROOT / f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{row['seed']}"
        with np.load(root / "encoder.npz") as z:
            phi = z["phi"]
        with np.load(root / f"inputs/iid_K26_EbN0{row['snr']}.npz") as z:
            y, truth, variance = z["y"][row["frame"]], tuple(sorted(map(int, z["message_ids"][row["frame"]]))), float(z["noise_var"])
        if hashlib.sha256(y.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("Retention input mismatch")
        def count_score(words):
            r = y - phi[:, words].sum(1)
            return math.lgamma(27) - sum(math.lgamma(c + 1) for c in Counter(words).values()) - r @ r / (2 * variance)
        states = [tuple(w) for w in row["meta"]["retained_states"]]
        log_ratio = count_score(truth) - logsumexp([count_score(w) for w in states])
        if truth in states:
            raise AssertionError("Failed-frame omitted-truth witness does not apply")
        # Posterior beam mass <= 1/(1 + omega(truth)/Z_beam); use logs to avoid rounding to zero.
        log_beam_mass_upper = -float(np.logaddexp(0., log_ratio))
        words, local = single_slot_optimum(phi, y, states[0], variance)
        excess = list((Counter(words) - Counter(truth)).elements())
        missing = list((Counter(truth) - Counter(words)).elements())
        residual = y - phi[:, words].sum(1)
        pair, checked = None, 0
        for old in itertools.combinations(excess, 2):
            for new in itertools.combinations(missing, 2):
                delta = phi[:, new].sum(1) - phi[:, old].sum(1)
                gain = float((residual @ delta - delta @ delta / 2) / variance)
                checked += 1
                if pair is None or gain > pair["log_gain"]:
                    d1, d2 = phi[:, new[0]] - phi[:, old[0]], phi[:, new[1]] - phi[:, old[1]]
                    pair = {"old": old, "new": new, "log_gain": gain,
                            "single_log_gains": [float((residual @ d - d @ d / 2) / variance) for d in (d1, d2)],
                            "interaction_bonus": float(-d1 @ d2 / variance)}
        record = {k: row[k] for k in ("seed", "snr", "frame", "input_sha256", "pupe")}
        record.update(log_truth_over_beam_evidence=float(log_ratio), log_beam_mass_upper=log_beam_mass_upper,
                      first_lost=next(t["depth"] for t in row["meta"]["trace"] if not t["retained_compatible"]),
                      local_optimum=words, local_wrong_copies=len(excess), local_search=local,
                      truth_directed_pairs_checked=checked, best_truth_pair=pair)
        result.append(record)
        print(json.dumps(record), flush=True)
    write_json(target, {"scope": "oracle diagnostics; explicit M and truth-pair search; no receiver performance claim",
                        "runtime": source_hashes(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "input_frames_sha256": hashlib.sha256((out / "frames.jsonl").read_bytes()).hexdigest(), "records": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--study", choices=("pilot", "discovery", "retention", "covariance", "decisions", "screen_validation",
                                          "pool", "continuation", "continuation_response", "tilted_cut", "tilted_full_cut",
                                          "root_tilt", "partition_collision"),
                        default="pilot")
    args = parser.parse_args()
    if not 1 <= args.frames <= 256:
        parser.error("frames must be in [1,256]")
    if args.study == "partition_collision":
        partition_collision_audit(args.out)
    elif args.study == "root_tilt":
        covariance_experiment(args.out, tilted=True)
    elif args.study == "tilted_full_cut":
        tilted_cut_audit(args.out, full_panel=True)
    elif args.study == "tilted_cut":
        tilted_cut_audit(args.out)
    elif args.study == "continuation_response":
        continuation_response_audit(args.out)
    elif args.study == "continuation":
        continuation_audit(args.out)
    elif args.study == "pool":
        pool_experiment(args.out)
    elif args.study == "screen_validation":
        discovery_experiment(args.out, 8, start_frame=4, seeds=(3201, 3202, 3203), arms=("character8_W32",))
    elif args.study == "decisions":
        decision_audit(args.out)
    elif args.study == "covariance":
        covariance_experiment(args.out)
    elif args.study == "retention":
        retention_audit(args.out)
    else:
        (discovery_experiment if args.study == "discovery" else experiment)(args.out, args.frames)
