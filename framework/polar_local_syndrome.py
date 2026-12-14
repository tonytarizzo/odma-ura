"""Ordered full-code proposals from a locally constrained raw-coordinate image.

The punctured metric orders candidates; every proposal satisfies the entire CRC/polar code.
Floating min-plus calculations are not directed-rounding certificates.
"""

import heapq
import time

import numpy as np

from framework.polar_projected_code import BinaryBasis, integer


def selected_image(keys, reliability, dimension, extra_checks):
    order = np.argsort(-np.asarray(reliability), kind="stable")
    basis, independent = BinaryBasis(), []
    for position in order:
        if basis.add(keys[int(position)]):
            independent.append(int(position))
        if len(independent) == dimension:
            break
    if len(independent) != dimension:
        raise ValueError("Original generator does not have the required full payload rank")
    independent_set = set(independent)
    extras = [int(position) for position in order if int(position) not in independent_set and keys[int(position)] != 0][:extra_checks]
    if len(extras) != extra_checks:
        raise ValueError("Not enough nonconstant nonbasis coordinates for the specified local checks")
    expressions = [basis.express(keys[position]) for position in extras]
    columns = [sum(((row >> bit) & 1) << check for check, row in enumerate(expressions)) for bit in range(dimension)]
    columns.extend(1 << check for check in range(extra_checks))
    inverse = np.array([[(basis.express(1 << source) >> bit) & 1 for source in range(dimension)]
                        for bit in range(dimension)], dtype=np.uint8)
    return np.array(independent + extras), np.array(columns, dtype=np.uint32), inverse


def syndrome(columns, bits):
    value = 0
    for column, bit in zip(columns, bits):
        if bit:
            value ^= int(column)
    return value


def suffix_costs(weights, columns, checks):
    states = np.arange(1 << checks, dtype=np.uint32)
    costs = np.full((len(weights) + 1, len(states)), np.inf)
    costs[-1, 0] = 0.0
    for index in range(len(weights) - 1, -1, -1):
        costs[index] = np.minimum(costs[index + 1], weights[index] + costs[index + 1, states ^ columns[index]])
    return costs


def ordered_errors(weights, columns, target, costs, list_size, max_nodes, max_heap):
    """Best-first paths with exact local suffix minima; caps preserve the unresolved frontier."""
    length = len(weights)
    root = (float(costs[0, target]), 0, 0, int(target), 0.0, 0)
    if not np.isfinite(root[0]):
        raise ValueError("The local syndrome has no finite-weight completion")
    queue, errors, values = [root], [], []
    popped, expanded, created, maximum_heap, serial = 0, 0, 1, 1, 0
    termination = "exhausted"
    while queue and len(errors) < list_size:
        if popped >= max_nodes:
            termination = "node_cap"
            break
        node = heapq.heappop(queue)
        bound, negative_depth, _, remaining, accumulated, error = node
        depth = -negative_depth
        popped += 1
        if depth == length:
            if remaining:
                raise AssertionError("Terminal path violates its local syndrome")
            errors.append(error)
            values.append(accumulated)
            continue
        children = []
        for bit in (0, 1):
            updated = remaining ^ (int(columns[depth]) if bit else 0)
            weight = accumulated + bit * float(weights[depth])
            priority = weight + float(costs[depth + 1, updated])
            if np.isfinite(priority):
                serial += 1
                children.append((priority, -depth - 1, serial, updated, weight, error | (bit << depth)))
        if len(queue) + len(children) > max_heap:
            heapq.heappush(queue, node)
            termination = "heap_cap"
            break
        for child in children:
            heapq.heappush(queue, child)
        created += len(children)
        expanded += 1
        maximum_heap = max(maximum_heap, len(queue))
    if len(errors) == list_size:
        termination = "list_size"
    frontier = float(queue[0][0]) if queue else None
    metadata = dict(termination=termination, complete_requested_list=termination in ("list_size", "exhausted"),
                    exhausted=not queue, candidates=len(errors), nodes_popped=popped, nodes_expanded=expanded,
                    nodes_created=created, maximum_heap=maximum_heap, final_heap=len(queue), frontier_lower_bound=frontier,
                    suffix_minimum=float(costs[0, target]), tie_order="greater depth, then insertion order")
    return errors, np.asarray(values), metadata


class LocalSyndromeCode:
    """LC-OSD-style complete-word discovery; extra_checks=0 is weighted codeword guessing."""

    def __init__(self, code, extra_checks=16, list_size=4096, max_nodes=2_000_000, max_heap=2_000_000):
        started = time.perf_counter()
        values = (extra_checks, list_size, max_nodes, max_heap)
        if any(not isinstance(value, (int, np.integer)) for value in values):
            raise ValueError("Require integer local check, list and work budgets")
        if not 0 <= extra_checks <= min(20, code.n - code.payload_bits) or min(list_size, max_nodes, max_heap) < 1:
            raise ValueError("Invalid local syndrome dimension or enumeration budget")
        self.code, self.b = code, code.payload_bits
        self.extra_checks, self.list_size = int(extra_checks), int(list_size)
        self.max_nodes, self.max_heap = int(max_nodes), int(max_heap)
        self.generator = code.encode(np.eye(self.b, dtype=np.uint8)).T
        self.keys = [integer(row) for row in self.generator]
        if len(BinaryBasis(self.keys).rows) != self.b:
            raise ValueError("Code generator is not injective on the declared payload")
        if sum(key != 0 for key in self.keys) < self.b + self.extra_checks:
            raise ValueError("Not enough nonconstant coordinates for the specified local checks")
        self.metadata = dict(payload_bits=self.b, code_length=code.n, extra_checks=self.extra_checks,
                             list_size=self.list_size, local_length=self.b + self.extra_checks,
                             syndrome_states=1 << self.extra_checks, max_nodes=self.max_nodes, max_heap=self.max_heap,
                             dp_array_bytes=(self.b + self.extra_checks + 1) * (1 << self.extra_checks) * 8,
                             constant_outputs_excluded_from_local_selection=True,
                             setup_seconds=time.perf_counter() - started,
                             scope="Complete legal codeword proposals; local metric is a punctured single-user surrogate")

    def query(self, llr, truth=None):
        started = time.perf_counter()
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.code.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR for each original code coordinate")
        if truth is not None:
            truth = np.asarray(truth)
            if truth.shape != (self.b,) or np.any((truth != 0) & (truth != 1)):
                raise ValueError("Truth observer requires one binary payload")
            truth = truth.astype(np.uint8)
        selected, columns, inverse = selected_image(self.keys, np.abs(llr), self.b, self.extra_checks)
        hard = (llr < 0).astype(np.uint8)
        weights, target = np.abs(llr[selected]), syndrome(columns, hard[selected])
        selection_seconds = time.perf_counter() - started
        tick = time.perf_counter()
        costs = suffix_costs(weights, columns, self.extra_checks)
        dp_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        errors, local_weights, enumeration = ordered_errors(weights, columns, target, costs, self.list_size,
                                                            self.max_nodes, self.max_heap)
        list_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        basis_values = np.array([[(error >> bit) & 1 for bit in range(self.b)] for error in errors], dtype=np.uint8)
        basis_values = basis_values.reshape(len(errors), self.b) ^ hard[selected[:self.b]]
        candidates = (basis_values @ inverse) % 2
        encoded = self.code.encode(candidates) if len(candidates) else np.empty((0, self.code.n), dtype=np.uint8)
        full_weights = (encoded ^ hard) @ np.abs(llr)
        order = np.argsort(full_weights, kind="stable")
        physical_scores = np.abs(llr).sum() / 2 - full_weights
        reconstruction_seconds = time.perf_counter() - tick
        meta = dict(seconds=time.perf_counter() - started, selection_seconds=selection_seconds, dp_seconds=dp_seconds,
                    list_seconds=list_seconds, reconstruction_seconds=reconstruction_seconds, enumeration=enumeration,
                    selected_coordinates=selected.tolist(), local_weights=local_weights[order].tolist(),
                    full_weights=full_weights[order].tolist(), physical_scores=physical_scores[order].tolist(),
                    local_order_payload_indices=np.argsort(order).tolist(),
                    work=dict(dp_cells=(len(selected) + 1) * (1 << self.extra_checks),
                              dp_transitions=2 * len(selected) * (1 << self.extra_checks), dp_array_bytes=costs.nbytes,
                              reconstructed_words=len(errors), full_symbol_scores=len(errors) * self.code.n,
                              generator_bytes=self.generator.nbytes, candidate_array_bytes=candidates.nbytes,
                              encoded_array_bytes=encoded.nbytes),
                    probability_scope="No posterior normalization; exact algebraic local ordering uses floating arithmetic")
        if len(errors) and enumeration["frontier_lower_bound"] is not None:
            meta["conditional_ml_stopping_bound_met"] = enumeration["frontier_lower_bound"] >= float(full_weights.min())
        else:
            meta["conditional_ml_stopping_bound_met"] = bool(len(errors) and enumeration["exhausted"])
        if truth is not None:
            true_codeword = self.code.encode(truth)
            true_errors = true_codeword[selected] ^ hard[selected]
            true_weight = float(true_errors @ weights)
            hits = np.flatnonzero(np.all(candidates == truth, axis=1))
            meta.update(truth_in_candidates=bool(len(hits)), truth_basis_errors=int(true_errors[:self.b].sum()),
                        truth_local_errors=int(true_errors.sum()), truth_local_weight=true_weight,
                        truth_full_weight=float((true_codeword ^ hard) @ np.abs(llr)),
                        truth_local_position=int(hits[0]) + 1 if len(hits) else None,
                        enumerated_strictly_better_local=int(np.count_nonzero(local_weights < true_weight)))
        meta["seconds"] = time.perf_counter() - started
        return candidates[order], meta
