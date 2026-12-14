"""Fixed-top4 legal CRC-tail proposals after an unchanged ordinary SCL prefix search.

Scores are exact scalar-channel codeword metrics in real arithmetic. Earlier finite-prefix pruning
and the receiver's interference model remain approximations; always-legal outputs are not CRC detections.
"""

import time

import numpy as np

from baselines.polar import PolarCode, append_crc, polar_transform


def _integer(bits):
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def ordinary_checkpoint(code, llr, start_at, width_at):
    indices = np.full(code.n, -1, dtype=int)
    indices[code.information] = np.arange(code.k)
    prefix_bits = int(np.sum(code.information < start_at))
    checkpoint = None

    def visit(alpha, metrics, start, history):
        nonlocal checkpoint
        width, paths = alpha.shape[1], alpha.shape[0]
        if start == start_at and width == width_at:
            checkpoint = {"prefixes": history[:, :prefix_bits].copy(), "alpha": alpha.copy(), "metrics": metrics.copy()}
        if width == 1:
            if code.frozen[start]:
                bits = np.zeros((paths, 1), dtype=np.uint8)
                return bits, bits, metrics + np.logaddexp(0.0, -alpha[:, 0]), np.arange(paths), history
            both = metrics[:, None] + np.logaddexp(0.0, -alpha * np.array([1.0, -1.0]))
            chosen = np.argsort(both.ravel(), kind="stable")[:code.list_size]
            bits = (chosen % 2).astype(np.uint8)[:, None]
            updated = history[chosen // 2].copy()
            updated[:, indices[start]] = bits[:, 0]
            return bits, bits, both.ravel()[chosen], chosen // 2, updated
        half = width // 2
        a, b = alpha[:, :half], alpha[:, half:]
        f = np.logaddexp(0.0, a + b) - np.logaddexp(a, b)
        left, left_u, left_metrics, origins, left_history = visit(f, metrics, start, history)
        a, b = a[origins], b[origins]
        right_alpha = b + (1.0 - 2.0 * left) * a
        right, right_u, final_metrics, right_origins, final_history = visit(right_alpha, left_metrics, start + half, left_history)
        beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
        u = np.concatenate((left_u[right_origins], right_u), axis=1)
        return beta, u, final_metrics, origins[right_origins], final_history

    _, u, metrics, _, _ = visit(llr[None, :], np.zeros(1), 0, np.zeros((1, code.k), dtype=np.uint8))
    data = u[:, code.information]
    payload = data[:, :code.payload_bits]
    valid = np.all(append_crc(payload, code.crc_bits) == data, axis=1)
    selected = np.flatnonzero(valid)
    selected = selected[np.argsort(metrics[selected], kind="stable")]
    if checkpoint is None:
        raise AssertionError("Requested tail node was not visited")
    return payload[selected], metrics[selected], checkpoint


def _top_indices(scores, prefixes, dimension, count):
    """Partial selection with explicit full-payload tie order, including an all-equal score table."""
    flat = scores.ravel()
    count = min(count, len(flat))
    proposed = np.argpartition(flat, count - 1)[:count]
    boundary = float(np.max(flat[proposed]))
    selected = proposed[flat[proposed] < boundary].tolist()
    width = scores.shape[1]
    for row in sorted(range(len(prefixes)), key=lambda index: prefixes[index]):
        needed = count - len(selected)
        if not needed:
            break
        selected.extend((row * width + np.flatnonzero(scores[row] == boundary)[:needed]).tolist())
    selected.sort(key=lambda index: (float(flat[index]), (prefixes[index // width] << dimension) | (index % width)))
    return np.array(selected, dtype=np.int64)


class TailProposer:
    def __init__(self, code, tail_width=32):
        started = time.perf_counter()
        if type(code) is not PolarCode or code.crc_bits == 0:
            raise ValueError("Require the original CRC/polar code")
        if not isinstance(tail_width, int) or tail_width < 2 or tail_width > code.n or tail_width & (tail_width - 1):
            raise ValueError("Require a dyadic tail width within the code")
        self.code, self.width, self.start = code, tail_width, code.n - tail_width
        self.prefix_bits = int(np.sum(code.information[:code.payload_bits] < self.start))
        self.dimension = code.payload_bits - self.prefix_bits
        if not 1 <= self.dimension <= 15 or np.any(code.information[code.payload_bits:] < self.start):
            raise ValueError("Require1–15 free tail payload bits and all CRC inputs inside the tail")
        basis = np.eye(code.payload_bits, dtype=np.uint8)
        inputs = np.zeros((code.payload_bits, code.n), dtype=np.uint8)
        inputs[:, code.information] = append_crc(basis, code.crc_bits)
        output = polar_transform(inputs[:, self.start:])
        if not np.array_equal(output, code.encode(basis)[:, self.start:]):
            raise AssertionError("Constituent map differs from the original encoder")
        self.cosets, self.generator = output[:self.prefix_bits], output[self.prefix_bits:]
        self.characters = np.array([_integer(row) for row in self.generator.T], dtype=np.int64)
        self.construction_seconds = time.perf_counter() - started
        self._scores = self._prefixes = self._prefix_integers = None

    def query(self, llr):
        started = time.perf_counter()
        self._scores = self._prefixes = self._prefix_integers = None
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.code.n,) or not np.isfinite(llr).all():
            raise ValueError("Expected one finite LLR per original coded bit")
        tick = time.perf_counter()
        ordinary, ordinary_metrics, state = ordinary_checkpoint(self.code, llr, self.start, self.width)
        checkpoint_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        prefixes, alpha = state["prefixes"], state["alpha"]
        prefix_integers = list(map(_integer, prefixes))
        if len(set(prefix_integers)) != len(prefixes):
            raise AssertionError("Retained payload prefixes must be distinct")
        offsets = state["metrics"] + (np.logaddexp(0., -np.abs(alpha)) + .5 * np.abs(alpha)).sum(axis=1)
        signs = 1. - 2. * ((prefixes @ self.cosets) % 2)
        scores = np.zeros((len(prefixes), 1 << self.dimension), dtype=np.float64)
        np.add.at(scores, (np.arange(len(prefixes))[:, None], self.characters[None, :]), alpha * signs)
        coefficient_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        width = 1
        while width < scores.shape[1]:
            view = scores.reshape(len(prefixes), -1, 2 * width)
            left = view[..., :width].copy()
            view[..., :width] += view[..., width:]
            view[..., width:] = left - view[..., width:]
            width *= 2
        scores *= -.5
        scores += offsets[:, None]
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite completed tail metrics")
        fwht_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        selected = _top_indices(scores, prefix_integers, self.dimension, 5)
        returned = selected[:4]
        tail_metrics = scores.ravel()[returned].copy()
        boundary_gap = float(scores.ravel()[selected[4]] - tail_metrics[-1]) if len(selected) > 4 else None
        selection_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        rows, suffixes = returned // scores.shape[1], returned % scores.shape[1]
        tails = ((suffixes[:, None] >> np.arange(self.dimension - 1, -1, -1)) & 1).astype(np.uint8)
        payloads = np.concatenate((prefixes[rows], tails), axis=1)
        encoded = self.code.encode(payloads)
        reconstruction_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        direct = np.logaddexp(0., -(1. - 2. * encoded) * llr).sum(axis=1)
        error = float(np.max(np.abs(direct - tail_metrics)))
        tolerance = 5e-12 * (1 + float(np.max(np.abs(direct))))
        if error > tolerance:
            raise AssertionError("Completed tail metrics disagree with original full-codeword metrics")
        verification_seconds = time.perf_counter() - tick
        self._scores, self._prefixes, self._prefix_integers = scores, prefixes, prefix_integers
        return {"payloads": payloads, "metrics": tail_metrics, "ordinary_payloads": ordinary,
                "ordinary_metrics": ordinary_metrics, "checkpoint": state,
                "meta": {"seconds": time.perf_counter() - started, "checkpoint_seconds": checkpoint_seconds,
                "coefficient_seconds": coefficient_seconds, "fwht_seconds": fwht_seconds, "selection_seconds": selection_seconds,
                "reconstruction_seconds": reconstruction_seconds, "metric_verification_seconds": verification_seconds,
                "maximum_metric_error": error, "metric_tolerance": tolerance, "fourth_fifth_gap": boundary_gap,
                "boundary_within_twice_metric_tolerance": boundary_gap is not None and boundary_gap <= 2 * tolerance,
                "retained_prefixes": len(prefixes), "tail_dimension": self.dimension, "complete_tail_scores": scores.size,
                "fwht_additions_subtractions": scores.size * self.dimension, "score_table_bytes": scores.nbytes,
                "affine_table_bytes": self.cosets.nbytes + self.generator.nbytes + self.characters.nbytes,
                "ordinary_candidates": len(ordinary), "tail_candidates": len(payloads),
                "common_union_candidates": len(set(map(tuple, ordinary)).union(map(tuple, payloads))),
                "scope": "Top4 legal completions of retained ordinary prefixes; scalar-channel surrogate, not a CRC detection."}}

    def rank(self, payload):
        """Observer after query completion; no target affects prefix search or selected outputs."""
        if self._scores is None:
            raise ValueError("Run a query before observing a rank")
        payload = np.asarray(payload)
        if payload.shape != (self.code.payload_bits,) or np.any((payload != 0) & (payload != 1)):
            raise ValueError("Require one binary full payload")
        prefix, suffix = _integer(payload[:self.prefix_bits]), _integer(payload[self.prefix_bits:])
        if prefix not in self._prefix_integers:
            return {"prefix_retained": False, "rank": None, "metric": None}
        row = self._prefix_integers.index(prefix)
        metric = float(self._scores[row, suffix])
        rank = 1 + int(np.count_nonzero(self._scores < metric))
        for index, other in enumerate(self._prefix_integers):
            if other < prefix:
                rank += int(np.count_nonzero(self._scores[index] == metric))
            elif other == prefix:
                rank += int(np.count_nonzero(self._scores[index, :suffix] == metric))
        return {"prefix_retained": True, "rank": rank, "metric": metric}
