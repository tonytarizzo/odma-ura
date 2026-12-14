"""CRC/polar derivative-code beam; scores are dependent surrogates, not posterior evidence."""

from dataclasses import dataclass
from itertools import combinations
import time

import numpy as np


class BinaryBasis:
    def __init__(self, rows=()):
        self.rows, self.pivots = [], {}
        for row in rows:
            self.add(int(row))

    def reduce(self, row):
        coordinate = 0
        while row:
            pivot = row.bit_length() - 1
            if pivot not in self.pivots:
                break
            other, value = self.pivots[pivot]
            row ^= other
            coordinate ^= value
        return row, coordinate

    def add(self, row):
        rest, coordinate = self.reduce(row)
        if not rest:
            return False
        coordinate ^= 1 << len(self.rows)
        self.pivots[rest.bit_length() - 1] = rest, coordinate
        self.rows.append(row)
        return True

    def express(self, row):
        rest, coordinate = self.reduce(row)
        if rest:
            raise ValueError("Row lies outside the retained binary span")
        return coordinate


def integer(row):
    return sum(int(bit) << j for j, bit in enumerate(row))


def fwht(values):
    result = np.asarray(values, dtype=float).copy()
    width = 1
    while width < result.size:
        view = result.reshape(-1, 2 * width)
        left, right = view[:, :width].copy(), view[:, width:].copy()
        view[:, :width], view[:, width:] = left + right, left - right
        width *= 2
    return result


def boxplus(values):
    """Parity LLR of independent binary channels; independence is a surrogate assumption here."""
    values = np.asarray(values, dtype=float)
    result = values[..., 0].copy()
    for other in np.moveaxis(values[..., 1:], -1, 0):
        a, b = np.abs(result), np.abs(other)
        correction = np.log1p(np.exp(-np.abs(result + other))) - np.log1p(np.exp(-np.abs(result - other)))
        result = np.sign(result) * np.sign(other) * np.minimum(a, b) + correction
    return result


def top_indices(scores, count):
    scores = np.asarray(scores).ravel()
    count = min(count, scores.size)
    if count == scores.size:
        selected = np.arange(scores.size)
    else:
        threshold = np.partition(scores, scores.size - count)[scores.size - count]
        better = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)[:count - better.size]
        selected = np.concatenate((better, tied))
    return selected[np.lexsort((selected, -scores[selected]))]


def enumerated_indices(weights):
    values = np.arange(1 << len(weights), dtype=np.uint32)
    result = np.zeros(values.size, dtype=np.uint32)
    for bit, weight in enumerate(weights):
        if weight:
            result ^= ((values >> bit) & 1) * np.uint32(weight)
    return result


@dataclass
class ProjectionLeaf:
    axes: tuple
    cosets: np.ndarray
    rows: tuple
    basis: BinaryBasis
    characters: np.ndarray

    @property
    def rank(self):
        return len(self.basis.rows)

    def table(self, llr):
        projected = boxplus(llr[self.cosets])
        coefficients = np.bincount(self.characters, weights=projected / 2, minlength=1 << self.rank)
        return fwht(coefficients)


class ProjectedCode:
    """Complete legal payload proposals using a bounded globally compatible projection beam."""

    def __init__(self, code, beam_size=64, max_expansion=1 << 20, max_leaf_rank=17):
        started = time.perf_counter()
        if beam_size < 1 or max_expansion < beam_size or not 0 <= max_leaf_rank <= 20:
            raise ValueError("Invalid beam, materialized expansion, or local image budget")
        self.code, self.b = code, code.payload_bits
        self.beam_size, self.max_expansion = int(beam_size), int(max_expansion)
        generator = code.encode(np.eye(self.b, dtype=np.uint8)).T
        axes_count = code.n.bit_length() - 1
        all_leaves = []
        for axes in list(combinations(range(axes_count), 1)) + list(combinations(range(axes_count), 2)):
            mask = sum(1 << axis for axis in axes)
            representatives = np.array([j for j in range(code.n) if not j & mask], dtype=int)
            offsets = np.array([sum(((value >> k) & 1) << axis for k, axis in enumerate(axes))
                                for value in range(1 << len(axes))], dtype=int)
            cosets = representatives[:, None] ^ offsets
            projected = np.bitwise_xor.reduce(generator[cosets], axis=1)
            rows = tuple(integer(row) for row in projected)
            basis = BinaryBasis(rows)
            characters = np.array([basis.express(row) for row in rows], dtype=np.int64 if len(basis.rows) < 63 else object)
            all_leaves.append(ProjectionLeaf(axes, cosets, rows, basis, characters))
        self.structural_profile = [{"axes": leaf.axes, "rank": leaf.rank} for leaf in all_leaves]
        first_axes = {leaf.axes[0] for leaf in all_leaves if len(leaf.axes) == 1 and 0 < leaf.rank <= max_leaf_rank}
        self.leaves = [leaf for leaf in all_leaves if leaf.rank and
                       ((len(leaf.axes) == 1 and leaf.axes[0] in first_axes) or
                        (len(leaf.axes) == 2 and not first_axes.intersection(leaf.axes)))]
        if any(leaf.rank > max_leaf_rank for leaf in self.leaves):
            raise ValueError("A depth-two image exceeds the frozen exact-table rank budget")
        global_basis, remaining, stages = BinaryBasis(), list(range(len(self.leaves))), []
        while remaining:
            first = [j for j in remaining if len(self.leaves[j].axes) == 1]
            if first:
                chosen = min(first, key=lambda j: (self.leaves[j].rank, self.leaves[j].axes))
            else:
                gains = {}
                for j in remaining:
                    trial = BinaryBasis(global_basis.rows)
                    gains[j] = sum(trial.add(row) for row in self.leaves[j].basis.rows)
                chosen = min(remaining, key=lambda j: (-gains[j] / (1 << self.leaves[j].rank), self.leaves[j].axes))
            start = len(global_basis.rows)
            for row in self.leaves[chosen].basis.rows:
                global_basis.add(row)
            stop = len(global_basis.rows)
            ready = [j for j in remaining if all(global_basis.reduce(row)[0] == 0 for row in self.leaves[j].basis.rows)]
            ready.sort(key=lambda j: (j != chosen, self.leaves[j].axes))
            remaining = [j for j in remaining if j not in ready]
            stages.append({"start": start, "stop": stop, "leaves": ready})
        if len(global_basis.rows) != self.b:
            raise ValueError(f"Projection constraints have rank {len(global_basis.rows)}, need all {self.b} payload bits")
        self.basis, self.stages = global_basis, stages
        self.inverse = np.array([[(global_basis.express(1 << j) >> bit) & 1 for j in range(self.b)]
                                 for bit in range(self.b)], dtype=np.uint8)
        self.weights = []
        for leaf in self.leaves:
            weights = np.zeros(self.b, dtype=np.uint32)
            for local_bit, row in enumerate(leaf.basis.rows):
                coordinate = global_basis.express(row)
                for bit in range(self.b):
                    weights[bit] ^= ((coordinate >> bit) & 1) << local_bit
            self.weights.append(weights)
        for stage in self.stages:
            start, stop = stage["start"], stage["stop"]
            stage["separable"] = all(not np.any(self.weights[j][:start]) or not np.any(self.weights[j][start:stop])
                                     for j in stage["leaves"])
        self.setup_seconds = time.perf_counter() - started
        self.metadata = dict(payload_bits=self.b, beam_size=self.beam_size, max_materialized_expansion=self.max_expansion,
                             scored_leaves=len(self.leaves), structural_leaves=len(all_leaves), rank=len(global_basis.rows),
                             leaf_profile=[dict(axes=leaf.axes, rank=leaf.rank) for leaf in self.leaves],
                             table_entries=sum(1 << leaf.rank for leaf in self.leaves),
                             fwht_additions=sum(leaf.rank * (1 << leaf.rank) for leaf in self.leaves),
                             setup_seconds=self.setup_seconds,
                             stages=[dict(axes=[self.leaves[j].axes for j in stage["leaves"]], **stage) for stage in self.stages])

    def query(self, llr, truth=None):
        started = time.perf_counter()
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.code.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per original code coordinate")
        true_coordinates = None
        if truth is not None:
            truth = np.asarray(truth)
            if truth.shape != (self.b,) or np.any((truth != 0) & (truth != 1)):
                raise ValueError("Truth observer requires one binary payload")
            truth = truth.astype(np.uint8)
            source = integer(truth)
            true_coordinates = np.array([(row & source).bit_count() % 2 for row in self.basis.rows], dtype=np.uint8)
        tables = [leaf.table(llr) for leaf in self.leaves]
        table_seconds = time.perf_counter() - started
        states, scores = np.zeros((1, self.b), dtype=np.uint8), np.zeros(1)
        trace, first_pruned, true_score = [], None, 0.0
        work = dict(conceptual_expansions=0, materialized_expansions=0, local_score_evaluations=0,
                    maximum_materialized_expansion=0, separable_stages=0, new_assignments_enumerated=0,
                    cartesian_pairs_evaluated=0, table_entries=self.metadata["table_entries"],
                    fwht_additions=self.metadata["fwht_additions"])
        for stage_index, stage in enumerate(self.stages):
            start, stop = stage["start"], stage["stop"]
            gain, parent_count = stop - start, len(states)
            new_count = 1 << gain
            conceptual = parent_count * new_count
            work["conceptual_expansions"] += conceptual
            work["new_assignments_enumerated"] += new_count
            if new_count > self.max_expansion:
                raise RuntimeError("A single projection extension exceeds the frozen materialized expansion cap")
            before = None if truth is None else np.flatnonzero(np.all(states[:, :start] == true_coordinates[:start], axis=1))
            new_indices, old_indices = {}, {}
            for j in stage["leaves"]:
                weights = self.weights[j]
                old_indices[j] = np.zeros(parent_count, dtype=np.uint32)
                for bit in np.flatnonzero(weights[:start]):
                    old_indices[j] ^= states[:, bit].astype(np.uint32) * weights[bit]
                new_indices[j] = enumerated_indices(weights[start:stop])
            if stage["separable"]:
                old_scores, new_scores = scores.copy(), np.zeros(new_count)
                for j in stage["leaves"]:
                    if np.any(self.weights[j][:start]):
                        old_scores += tables[j][old_indices[j]]
                        work["local_score_evaluations"] += parent_count
                    else:
                        new_scores += tables[j][new_indices[j]]
                        work["local_score_evaluations"] += new_count
                offsets = top_indices(new_scores, self.beam_size)
                combined = old_scores[:, None] + new_scores[offsets][None, :]
                work["separable_stages"] += 1
                materialized = max(new_count, combined.size)
                true_rank = None
                if truth is not None and len(before):
                    true_offset = integer(true_coordinates[start:stop])
                    true_score = float(old_scores[before[0]] + new_scores[true_offset])
                    true_flat = int(before[0]) * new_count + true_offset
                    greater, tied = 0, 0
                    for parent, old_score in enumerate(old_scores):
                        observer_scores = old_score + new_scores
                        greater += int(np.count_nonzero(observer_scores > true_score))
                        mask = observer_scores == true_score
                        tied += int(np.count_nonzero(mask[:max(0, min(new_count, true_flat - parent * new_count))]))
                    true_rank = 1 + greater + tied
            else:
                if conceptual > self.max_expansion:
                    raise RuntimeError("Coupled projection expansion exceeds the frozen materialized expansion cap")
                offsets = np.arange(new_count, dtype=np.uint32)
                combined = np.broadcast_to(scores[:, None], (parent_count, new_count)).copy()
                for j in stage["leaves"]:
                    combined += tables[j][old_indices[j][:, None] ^ new_indices[j][None, :]]
                    work["local_score_evaluations"] += conceptual
                materialized, true_rank = conceptual, None
                if truth is not None and len(before):
                    true_offset = integer(true_coordinates[start:stop])
                    true_flat = int(before[0]) * new_count + true_offset
                    true_score = float(combined.ravel()[true_flat])
                    flat = combined.ravel()
                    true_rank = 1 + int(np.count_nonzero(flat > true_score)) + int(np.count_nonzero(flat[:true_flat] == true_score))
            if materialized > self.max_expansion:
                raise RuntimeError("Projection materialization exceeds the frozen cap")
            selected = top_indices(combined, self.beam_size)
            work["cartesian_pairs_evaluated"] += combined.size
            parents, selected_offsets = selected // len(offsets), offsets[selected % len(offsets)]
            states = states[parents].copy()
            states[:, start:stop] = ((selected_offsets[:, None] >> np.arange(gain)) & 1).astype(np.uint8)
            scores = combined.ravel()[selected]
            work["materialized_expansions"] += materialized
            work["maximum_materialized_expansion"] = max(work["maximum_materialized_expansion"], materialized)
            entry = dict(stage=stage_index, payload_rank=stop, new_bits=gain, parent_count=parent_count,
                         conceptual_expansion=conceptual, materialized_expansion=materialized, separable=stage["separable"],
                         axes=[self.leaves[j].axes for j in stage["leaves"]], best_score=float(scores[0]))
            if truth is not None:
                retained = bool(np.any(np.all(states[:, :stop] == true_coordinates[:stop], axis=1)))
                if first_pruned is None and not retained:
                    first_pruned = dict(stage=stage_index, payload_rank=stop, rank=true_rank)
                if not len(before):
                    for j in stage["leaves"]:
                        index = 0
                        for bit in np.flatnonzero(true_coordinates):
                            index ^= int(self.weights[j][bit])
                        true_score += float(tables[j][index])
                entry.update(truth_score=true_score, truth_rank=true_rank, truth_retained=retained)
            trace.append(entry)
        payloads = (states @ self.inverse) % 2
        physical = (1.0 - 2.0 * self.code.encode(payloads)) @ llr / 2
        order = np.argsort(-physical, kind="stable")
        meta = dict(seconds=time.perf_counter() - started, table_seconds=table_seconds, work=work, stages=trace,
                    surrogate_scores=scores[order].tolist(), physical_scores=physical[order].tolist(),
                    score_scope="Unnormalized dependent projection surrogate; physical reranking is a single-user channel score")
        if truth is not None:
            leaf_ranks = []
            source = integer(truth)
            for leaf, table in zip(self.leaves, tables):
                index = sum(((row & source).bit_count() % 2) << bit for bit, row in enumerate(leaf.basis.rows))
                value = float(table[index])
                rank = 1 + int(np.count_nonzero(table > value)) + int(np.count_nonzero(table[:index] == value))
                leaf_ranks.append(dict(axes=leaf.axes, dimension=leaf.rank, rank=rank, score=value))
            meta.update(first_pruned=first_pruned, truth_surrogate=true_score, best_surrogate=float(scores.max()),
                        truth_in_candidates=bool(np.any(np.all(payloads == truth, axis=1))), leaf_ranks=leaf_ranks)
        meta["seconds"] = time.perf_counter() - started
        return payloads[order], meta
