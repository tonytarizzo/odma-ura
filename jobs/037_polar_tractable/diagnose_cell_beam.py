"""Joint occupancy beam over pattern groups and affine payload cells; diagonal-Gaussian diagnostic."""

from collections import Counter
import argparse
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_tractable import sparse_readout
from diagnose_joint_prefix import payload_from_path


@dataclass
class Cell:
    patterns: tuple
    keys: tuple
    signs: np.ndarray
    free: int
    path: tuple = ()

    @property
    def leaf(self):
        return len(self.patterns) == 1 and self.free == 0

    @property
    def entropy(self):
        return math.log(len(self.patterns)) + self.free.bit_count() * math.log(2)

    def contains(self, model, word):
        p, v = model.split(word)
        return p in self.patterns and all(((q & v).bit_count() & 1) == value for q, value in self.path)

    def moments(self, model, full=False):
        """Exact conditional mean and diagonal covariance; optional dense covariance for finite checks."""
        p = np.array(self.patterns)
        pos, amp = model.positions[p], model.amplitudes[p]
        constant = np.array([key == 0 for key in self.keys])
        local_mean = amp * self.signs * constant
        mu = np.bincount(pos.ravel(), weights=local_mean.ravel(), minlength=model.n) / len(p)
        second = np.bincount(pos.ravel(), weights=(amp * amp).ravel(), minlength=model.n) / len(p)
        indices = np.flatnonzero(second)
        variance = second[indices] - mu[indices] ** 2
        if not full:
            return indices, mu[indices], variance
        equal = np.array([[g == h for h in self.keys] for g in self.keys])
        moment = np.zeros((model.n, model.n))
        for positions, amplitudes in zip(pos, amp):
            signed = amplitudes * self.signs
            moment[np.ix_(positions, positions)] += np.outer(signed, signed) * equal / len(p)
        return mu, moment - np.outer(mu, mu)

    def split(self, character=None, pattern_split="balanced"):
        if len(self.patterns) > 1:
            cut = len(self.patterns) // 2 if pattern_split == "balanced" else 1
            return (Cell(self.patterns[:cut], self.keys, self.signs, self.free, self.path),
                    Cell(self.patterns[cut:], self.keys, self.signs, self.free, self.path)), cut / len(self.patterns)
        if self.leaf or character is None or not character or character & ~self.free:
            raise ValueError("Require a nonzero unresolved parity for a nonterminal fixed-pattern cell")
        pivot = 1 << (character.bit_length() - 1)
        changed = np.array([bool(key & pivot) for key in self.keys])
        keys = tuple(key ^ character if key & pivot else key for key in self.keys)
        return tuple(Cell(self.patterns, keys, self.signs * (1 - 2 * changed * value), self.free ^ pivot,
                          self.path + ((character, value),)) for value in (0, 1)), .5

    def word(self, model):
        if not self.leaf:
            raise ValueError("Cannot label an unresolved cell by a full message")
        return (int(self.patterns[0]) << model.b) | payload_from_path(self.path)


@dataclass
class State:
    counts: dict
    mean: np.ndarray
    variance: np.ndarray
    log_prior: float
    score: float


def gaussian_score(y, mean, variance, log_prior):
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError("Nonpositive or nonfinite conditional variance")
    return float(log_prior - .5 * np.sum(np.log(variance) + (y - mean) ** 2 / variance))


def select_character(cell, states, probabilities, identifier, scenario, rule):
    if rule == "payload":
        return 1 << (cell.free.bit_length() - 1)
    model, p = scenario.model, cell.patterns[0]
    positions, amplitudes = model.positions[p], model.amplitudes[p]
    mean = amplitudes * cell.signs * np.array([g == 0 for g in cell.keys])
    field = np.zeros(model.code.n)
    for state, probability in zip(states, probabilities):
        count = state.counts.get(identifier, 0)
        if count:
            outside_residual = scenario.y[positions] - state.mean[positions] + count * mean
            field += probability * count * outside_residual / state.variance[positions]
    coefficients = {}
    for key, value in zip(cell.keys, field * amplitudes * cell.signs):
        if key:
            coefficients[key] = coefficients.get(key, 0.) + float(value)
    if not coefficients:
        raise ValueError("Unresolved payload has no nonconstant generator character")
    return min(coefficients, key=lambda key: (-abs(coefficients[key]), key))


def run(scenario, *, width=32, max_refinements=10000, pattern_order="energy", pattern_split="balanced",
        parity_rule="adaptive", priority="mass_entropy", pattern_counts=None, observer=None):
    """Return counts/meta. A cap returns an explicit incomplete result, without inventing leaf messages.

    pattern_counts is an oracle-labelled diagnostic conditioning event, never inferred from truth internally.
    observer receives states after pruning; its return value cannot affect decisions.
    """
    if not isinstance(width, int) or width < 1 or not isinstance(max_refinements, int) or max_refinements < 0:
        raise ValueError("Require positive integer width and nonnegative integer refinement cap")
    if pattern_order not in ("energy", "natural") or pattern_split not in ("balanced", "isolate"):
        raise ValueError("Unknown pattern partition rule")
    if parity_rule not in ("adaptive", "payload") or scenario.sampling != "iid":
        raise ValueError("Unknown parity rule or non-IID source")
    if priority not in ('mass_entropy', 'density'):
        raise ValueError("Unknown refinement priority")
    started, model, stats = time.perf_counter(), scenario.model, Counter()
    if pattern_order == "energy":
        order = np.argsort(-np.abs(scenario.y[model.positions]).sum(axis=1), kind="stable")
        stats['pattern_screen_entries'] = model.p * model.code.n
    else:
        order = np.arange(model.p)
    root = Cell(tuple(map(int, order)), tuple(model.keys), np.ones(model.code.n), (1 << model.b) - 1)
    cells, moments = {}, {}

    def add(cell):
        identifier = stats['cells_created']
        stats['cells_created'] += 1
        stats['moment_pattern_symbol_entries'] += len(cell.patterns) * model.code.n
        cells[identifier], moments[identifier] = cell, cell.moments(model)
        return identifier

    if pattern_counts is None:
        counts = {add(root): scenario.k}
    else:
        if (sum(pattern_counts.values()) != scenario.k or any(int(c) != c or c < 1 for c in pattern_counts.values())
                or any(not 0 <= int(p) < model.p for p in pattern_counts)):
            raise ValueError("Supplied positive pattern occupancies must sum to K")
        counts = {add(Cell((int(p),), root.keys, root.signs, root.free)): int(c) for p, c in sorted(pattern_counts.items())}
    mean, variance = np.zeros(model.n), np.full(model.n, scenario.noise_var)
    for identifier, count in counts.items():
        indices, mu, var = moments[identifier]
        mean[indices] += count * mu
        variance[indices] += count * var
    states = [State(counts, mean, variance, 0., gaussian_score(scenario.y, mean, variance, 0.))]
    trace = []
    if observer is not None:
        observer(0, cells, states, {})
    complete = False
    for step in range(max_refinements + 1):
        active = [identifier for identifier, cell in cells.items() if not cell.leaf]
        if not active:
            complete = True
            break
        if step == max_refinements:
            break
        probabilities = np.exp([state.score for state in states] - logsumexp([state.score for state in states]))
        occupancy = {i: sum(p * state.counts.get(i, 0) for state, p in zip(states, probabilities)) for i in active}
        def importance(i):
            if priority == 'mass_entropy':
                return occupancy[i] * cells[i].entropy
            return math.log(occupancy[i]) - cells[i].entropy if occupancy[i] > 0 else -math.inf
        identifier = min(active, key=lambda i: (-importance(i), i))
        cell = cells[identifier]
        character = (select_character(cell, states, probabilities, identifier, scenario, parity_rule)
                     if len(cell.patterns) == 1 else None)
        children, rho = cell.split(character, pattern_split)
        left, right = [add(child) for child in children]
        indices = np.union1d(moments[left][0], moments[right][0])

        def align(i, column):
            values = np.zeros(len(indices))
            values[np.searchsorted(indices, moments[i][0])] = moments[i][column]
            return values

        old_mu, left_mu, right_mu = [align(i, 1) for i in (identifier, left, right)]
        old_var, left_var, right_var = [align(i, 2) for i in (identifier, left, right)]
        heap, serial = [], 0
        for state in states:
            count = state.counts.get(identifier, 0)
            for t in range(count + 1):
                if not count:
                    child = state
                else:
                    log_prior = (state.log_prior + math.lgamma(count + 1) - math.lgamma(t + 1)
                                 - math.lgamma(count - t + 1) + t * math.log(rho) + (count - t) * math.log1p(-rho))
                    mu, var = state.mean.copy(), state.variance.copy()
                    mu[indices] += t * left_mu + (count - t) * right_mu - count * old_mu
                    var[indices] += t * left_var + (count - t) * right_var - count * old_var
                    if np.min(var) < scenario.noise_var * (1 - 1e-9):
                        raise ValueError("Conditional variance update fell below the physical noise")
                    var = np.maximum(var, scenario.noise_var)
                    child_counts = {i: m for i, m in state.counts.items() if i != identifier}
                    if t:
                        child_counts[left] = t
                    if count - t:
                        child_counts[right] = count - t
                    child = State(child_counts, mu, var, log_prior, gaussian_score(scenario.y, mu, var, log_prior))
                    stats['state_scores'] += 1
                    stats['score_coordinates'] += model.n
                entry = (child.score, -serial, child)
                serial += 1
                if len(heap) < width:
                    heapq.heappush(heap, entry)
                elif entry[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, entry)
        states = [entry[2] for entry in sorted(heap, key=lambda entry: entry[:2], reverse=True)]
        live = set().union(*(state.counts for state in states))
        cells = {i: c for i, c in cells.items() if i in live}
        moments = {i: m for i, m in moments.items() if i in live}
        stats['refinements'] += 1
        stats['pattern_refinements' if character is None else 'payload_refinements'] += 1
        stats['peak_live_cells'] = max(stats['peak_live_cells'], len(cells))
        stats['peak_retained_moment_bytes'] = max(stats['peak_retained_moment_bytes'], sum(sum(x.nbytes for x in m) for m in moments.values()))
        stats['peak_state_array_bytes'] = max(stats['peak_state_array_bytes'], 4 * len(states) * model.n * 8)
        record = dict(step=step + 1, split_kind='pattern' if character is None else 'payload',
                      parent_id=identifier, character=character, child_ids=[left, right], split_probability=rho,
                      parent_patterns=len(cell.patterns), payload_free=cell.free.bit_count(), children_scored=serial,
                      retained=len(states), live_cells=len(cells), best_score=states[0].score)
        trace.append(record)
        if observer is not None:
            observer(step + 1, cells, states, record)
    meta = dict(complete=complete, reason='all_retained_cells_are_singletons' if complete else 'refinement_cap',
                oracle_pattern_counts=pattern_counts is not None, priority=priority, approximation='diagonal Gaussian conditional moments',
                work=dict(stats), trace=trace, seconds=time.perf_counter() - started, posterior_mass_certified=False)
    if not complete:
        return {}, meta
    words = [tuple(sorted(w for i, m in state.counts.items() for w in [cells[i].word(model)] * m)) for state in states]
    scores = []
    for state, sequence in zip(states, words):
        physical = sum((model.waveform(w) for w in sequence), np.zeros(model.n))
        np.testing.assert_allclose(state.mean, physical, atol=1e-10, rtol=0)
        np.testing.assert_allclose(state.variance, scenario.noise_var, atol=1e-10, rtol=0)
        # Independent final physical rescoring, with the full IID count prior (constants omitted).
        residual = scenario.y - physical
        scores.append(-float(residual @ residual) / (2 * scenario.noise_var)
                      - sum(math.lgamma(m + 1) for m in Counter(sequence).values()))
        stats['final_waveforms_encoded'] += len(sequence)
    probabilities = np.exp(scores - logsumexp(scores))
    counts, tails = sparse_readout(words, probabilities, scenario.k)
    meta.update(states=[list(w) for w in words], log_weights=scores, tail_probabilities=tails,
                work=dict(stats), seconds=time.perf_counter() - started)
    return counts, meta


def known_pattern_word_control(scenario, pattern_counts, width=32):
    """Explicit small-payload oracle comparator; whole words, same diagonal continuation and fixed pattern counts."""
    started, model = time.perf_counter(), scenario.model
    if model.b > 12 or sum(pattern_counts.values()) != scenario.k:
        raise ValueError("This full-payload reference requires b<=12 and supplied occupancies summing to K")
    order = sorted(pattern_counts, key=lambda p: (-np.abs(scenario.y[model.positions[p]]).sum(), p))
    slots = [p for p in order for _ in range(pattern_counts[p])]
    dictionaries, means, variances = {}, {}, {}
    for p in order:
        dictionaries[p] = np.stack([model.waveform((p << model.b) | v) for v in range(1 << model.b)])
        means[p], variances[p] = dictionaries[p].mean(0), dictionaries[p].var(0)
    remaining_mean = sum((means[p] for p in slots), np.zeros(model.n))
    variance = scenario.noise_var + sum((variances[p] for p in slots), np.zeros(model.n))
    states, evaluated = [((), np.zeros(model.n))], 0
    for p in slots:
        remaining_mean -= means[p]
        variance -= variances[p]
        unique = {}
        for words, signal in states:
            children = signal + dictionaries[p]
            residuals = scenario.y - remaining_mean - children
            scores = -.5 * np.sum(residuals ** 2 / variance, axis=1)
            for v, score in enumerate(scores):
                child = tuple(sorted((*words, (p << model.b) | v)))
                prior = -sum(math.lgamma(m + 1) for m in Counter(child).values())
                unique[child] = (float(score + prior), children[v])
            evaluated += len(scores)
        ranked = sorted(unique, key=lambda words: (-unique[words][0], words))[:width]
        states = [(words, unique[words][1]) for words in ranked]
    scores = [unique[words][0] for words, _ in states]
    counts, _ = sparse_readout([words for words, _ in states], np.exp(scores - logsumexp(scores)), scenario.k)
    return counts, dict(oracle_pattern_counts=True, payload_words_enumerated=len(order) * (1 << model.b),
                        word_extensions_scored=evaluated, seconds=time.perf_counter() - started)


def panel(out, large=False, priority='mass_entropy'):
    from baselines.polar import PolarCode
    from framework.polar_tractable import PolarModel, PolarScenario
    out.mkdir(parents=True, exist_ok=False)
    cases = [(4501, .5, 0)] if large else [(3202, 4, 0), (3202, 4, 2), (3202, 10, 2), (3203, 4, 0)]
    arms = [('balanced', False), ('isolate', False)] if large else [('balanced', False), ('isolate', False), ('balanced', True)]
    cap = (256 if priority == 'density' else 64) if large else 2000
    sources = [Path(__file__), ROOT / 'framework/polar_tractable.py', ROOT / 'baselines/polar.py',
               Path(__file__).with_name('diagnose_joint_prefix.py'), ROOT / 'tests/polar_cell_beam_test.py']
    manifest = dict(cases=cases, arms=arms, width=32, max_refinements=cap, sampling='iid', pattern_order='energy',
                    parity_rule='adaptive', priority=priority,
                    hypothesis='Joint affine occupancies may preserve useful explanations before full words.',
                    gate='Compare first compatible-state loss, completed count loss and full work; no population claim.',
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (out / 'design.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'sources').mkdir()
    for path in sources:
        shutil.copy2(path, out / 'sources' / path.name)
    references = []
    if not large:
        reference_path = Path(__file__).parent / 'results_discovery_2026-11-01/matched/frames.jsonl'
        references = [json.loads(line) for line in reference_path.read_text().splitlines()]
    with (out / 'frames.jsonl').open('x') as handle:
        for seed, snr, frame in cases:
            if large:
                from rollback_frames import geometry, make_frame
                model, _ = geometry(seed)
                scenario, labels = make_frame(model, seed, frame)
            else:
                folder = ROOT / f'jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}'
                with np.load(folder / 'encoder.npz') as data:
                    model = PolarModel(PolarCode(6, 32, 8), data['positions'], data['amplitudes'], 256)
                with np.load(folder / f'inputs/iid_K26_EbN0{snr}.npz') as data:
                    labels = list(map(int, data['message_ids'][frame]))
                    scenario = PolarScenario(model, data['y'][frame].copy(), 26, float(data['noise_var']))
            for split, oracle in arms:
                audit, observer_seconds = [], [0.]
                def observe(step, cells, states, record):
                    tick = time.perf_counter()
                    truth_counts, outside = Counter(), 0
                    for word in labels:
                        found = [i for i, cell in cells.items() if cell.contains(model, word)]
                        if len(found) > 1:
                            raise AssertionError('Cells ceased to be disjoint')
                        if found:
                            truth_counts[found[0]] += 1
                        else:
                            outside += 1
                    compatible = sum(not outside and state.counts == truth_counts for state in states)
                    audit.append(dict(step=step, compatible_states=compatible, outside_copies=outside,
                                      split_kind=record.get('split_kind', 'initial')))
                    observer_seconds[0] += time.perf_counter() - tick
                known = Counter(model.split(word)[0] for word in labels) if oracle else None
                counts, meta = run(scenario, width=32, max_refinements=cap, pattern_split=split, priority=priority,
                                   pattern_counts=known, observer=observe)
                truth = Counter(labels)
                misses = scenario.k - sum(min(counts.get(word, 0), count) for word, count in truth.items())
                controls = {r['arm']: r['pupe'] for r in references
                            if (r['seed'], r['snr'], r['frame']) == (seed, snr, frame)}
                row = dict(seed=seed, snr=snr, frame=frame, split=split, oracle=oracle,
                           y_sha256=hashlib.sha256(scenario.y.tobytes()).hexdigest(),
                           geometry_sha256=hashlib.sha256(model.positions.tobytes() + model.amplitudes.tobytes()).hexdigest(),
                           counts=sorted(counts.items()), misses=misses if meta['complete'] else None,
                           first_truth_loss=next((r for r in audit if not r['compatible_states']), None),
                           observer_seconds=observer_seconds[0], controls=controls, audit=audit, **meta)
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                print({k: row[k] for k in ('seed', 'snr', 'frame', 'split', 'oracle', 'complete', 'misses',
                                          'first_truth_loss', 'seconds')}, flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(receiver_records=len(cases) * len(arms), status='panel_finished')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--priority', choices=('mass_entropy', 'density'), default='mass_entropy')
    args = parser.parse_args()
    panel(args.out, args.large, args.priority)
