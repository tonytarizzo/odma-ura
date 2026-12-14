"""Completed-word top-L pruning at payload-bearing rate-one boundaries.

Outside those nodes the scalar prefix recursion remains exact-sum SCL. This is a different
finite-beam policy, not output-preserving compression or a full legal-code posterior.
"""

import heapq
import math
import time

import numpy as np

from baselines.polar import append_crc, polar_transform
from framework.polar_repetition_scl import RepetitionPolarCode, _repetition_update


ACTUAL_NODES = ((246, 2), (250, 2), (252, 4), (350, 2), (366, 2), (374, 2), (378, 2), (380, 4),
                (414, 2), (430, 2), (436, 4), (440, 8), (460, 4), (466, 2), (468, 4), (472, 8),
                (482, 2), (484, 4), (488, 8))


def _boundary_update(alpha, metrics, limit):
    alpha, metrics = np.asarray(alpha, dtype=np.float64), np.asarray(metrics, dtype=np.float64)
    if (alpha.ndim != 2 or not len(alpha) or metrics.shape != (len(alpha),) or alpha.shape[1] < 2
            or alpha.shape[1] & (alpha.shape[1]-1) or not np.isfinite(alpha).all() or not np.isfinite(metrics).all()):
        raise ValueError("Require finite parent metrics and nonempty power-of-two rate-one channels")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Require a positive integer boundary output limit")
    paths, width = alpha.shape
    magnitude = np.abs(alpha)
    order = np.argsort(magnitude, axis=1, kind='stable')
    energies = np.take_along_axis(magnitude, order, axis=1)
    hard = (alpha < 0).astype(np.uint8)
    with np.errstate(over='raise', invalid='raise'):
        base = metrics+np.logaddexp(0., -magnitude).sum(axis=1)
    if not np.isfinite(base).all():
        raise FloatingPointError("Nonfinite completed hard-word metric")
    heap = [(float(value), parent, 0, -1) for parent, value in enumerate(base)]
    heapq.heapify(heap)
    selected = []
    work = dict(input_paths=paths, sorted_coordinates=paths*width, heap_pushes=paths, heap_child_pushes=0, heap_pops=0,
                maximum_heap=paths, score_additions=0, reconstructed_flips=0)

    def score(parent, mask):
        value = float(base[parent])
        while mask:
            bit = mask & -mask
            value += float(energies[parent, bit.bit_length()-1])
            mask ^= bit
            work['score_additions'] += 1
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite canonical subset score")
        return value

    while heap and len(selected) < limit:
        value, parent, mask, highest = heapq.heappop(heap)
        selected.append((value, parent, mask))
        work['heap_pops'] += 1
        following = highest+1
        if following < width:
            children = [mask | (1 << following)]
            if highest >= 0:
                children.append((mask ^ (1 << highest)) | (1 << following))
            for child in children:
                key = (score(parent, child), parent, child)
                if key < (value, parent, mask):
                    raise FloatingPointError("Canonical subset-tree score lost monotonicity")
                heapq.heappush(heap, (*key, following))
                work['heap_pushes'] += 1
                work['heap_child_pushes'] += 1
            work['maximum_heap'] = max(work['maximum_heap'], len(heap))
    origins = np.array([parent for _, parent, _ in selected], dtype=np.int64)
    beta = hard[origins].copy()
    for row, (_, parent, mask) in enumerate(selected):
        while mask:
            bit = mask & -mask
            beta[row, order[parent, bit.bit_length()-1]] ^= 1
            mask ^= bit
            work['reconstructed_flips'] += 1
    u = polar_transform(beta)
    completed = np.array([value for value, _, _ in selected], dtype=np.float64)
    work.update(outputs=len(selected), reconstructed_beta_bits=int(beta.size),
        inverse_transform_xors=len(selected)*(width//2)*(width.bit_length()-1),
        node_array_bytes=sum(array.nbytes for array in (magnitude, order, energies, hard, base, origins, beta, u, completed)))
    return beta, u, completed, origins, work


class RateOneBoundaryPolarCode(RepetitionPolarCode):
    def __init__(self, payload_bits, n, crc_bits=16, list_size=128):
        super().__init__(payload_bits, n, crc_bits, list_size)
        payload_positions = np.zeros(self.n, dtype=bool)
        payload_positions[self.information[:self.payload_bits]] = True
        nodes = []

        def visit(start, width):
            if not self.frozen[start:start+width].any():
                if width > 1 and payload_positions[start:start+width].any():
                    nodes.append((start, width))
                return
            if width > 1:
                visit(start, width//2)
                visit(start+width//2, width//2)

        visit(0, self.n)
        self.boundary_nodes = tuple(nodes)
        if (self.payload_bits, self.n, self.crc_bits) == (87, 512, 16):
            if self.list_size != 128 or self.boundary_nodes != ACTUAL_NODES:
                raise ValueError("The declared actual-code boundary phase requires its fixed19 nodes and list128")
        self._boundary = np.zeros(2*self.n, dtype=bool)
        for start, width in self.boundary_nodes:
            self._boundary[(self.n+start)//width] = True
        self.last_work = None

    def decode_list(self, llr):
        started = time.perf_counter()
        self.last_work = None
        llr = np.asarray(llr, dtype=np.float64)
        if llr.shape != (self.n,) or not np.isfinite(llr).all():
            raise ValueError("Expected one finite LLR per coded bit")
        nodes = []

        def visit(alpha, metrics, start):
            width, paths = alpha.shape[1], len(metrics)
            node = (self.n+start)//width
            if width > 1 and self._rate_zero[node]:
                bits = np.zeros((paths, width), dtype=np.uint8)
                return bits, bits, metrics+np.logaddexp(0., -alpha).sum(axis=1), np.arange(paths)
            if width > 1 and self._repetition[node]:
                return _repetition_update(alpha, metrics, self.list_size)
            if width > 1 and self._boundary[node]:
                beta, u, updated, origins, work = _boundary_update(alpha, metrics, self.list_size)
                nodes.append(dict(start=start, width=width, **work))
                return beta, u, updated, origins
            if width == 1:
                if self.frozen[start]:
                    bits = np.zeros((paths, 1), dtype=np.uint8)
                    return bits, bits, metrics+np.logaddexp(0., -alpha[:, 0]), np.arange(paths)
                both = metrics[:, None]+np.logaddexp(0., -alpha*np.array([1., -1.]))
                chosen = np.argsort(both.ravel(), kind='stable')[:self.list_size]
                bits = (chosen % 2).astype(np.uint8)[:, None]
                return bits, bits, both.ravel()[chosen], chosen//2
            half = width//2
            a, b = alpha[:, :half], alpha[:, half:]
            f = np.logaddexp(0., a+b)-np.logaddexp(a, b)
            left, left_u, left_metrics, origins = visit(f, metrics, start)
            a, b = a[origins], b[origins]
            right_alpha = b+(1.-2.*left)*a
            right, right_u, final, right_origins = visit(right_alpha, left_metrics, start+half)
            beta = np.concatenate((left[right_origins] ^ right, right), axis=1)
            u = np.concatenate((left_u[right_origins], right_u), axis=1)
            return beta, u, final, origins[right_origins]

        with np.errstate(over='raise', invalid='raise'):
            _, u, metrics, _ = visit(llr[None, :], np.zeros(1), 0)
        if not np.isfinite(metrics).all():
            raise FloatingPointError("Nonfinite completed boundary-policy metric")
        data = u[:, self.information]
        payload = data[:, :self.payload_bits]
        valid = np.all(append_crc(payload, self.crc_bits) == data, axis=1)
        selected = np.flatnonzero(valid)
        selected = selected[np.argsort(metrics[selected], kind='stable')]
        totals = {key: sum(row[key] for row in nodes) for key in
            ('input_paths', 'sorted_coordinates', 'heap_pushes', 'heap_child_pushes', 'heap_pops', 'score_additions',
             'reconstructed_flips', 'reconstructed_beta_bits', 'inverse_transform_xors')}
        self.last_work = dict(nodes=nodes, boundary_calls=len(nodes), **totals,
            maximum_heap=max((row['maximum_heap'] for row in nodes), default=0),
            maximum_node_array_bytes=max((row['node_array_bytes'] for row in nodes), default=0),
            valid_payloads=len(selected), seconds=time.perf_counter()-started,
            scope='Completed local top-L with declared computed-score ties; future code constraints remain relaxed.')
        return payload[selected], metrics[selected]
