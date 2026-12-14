"""Root Plotkin conditioning with exact CRC cosets and a separate SCL budget per retained prefix."""

import time

import numpy as np

from baselines.polar import PolarCode, append_crc, polar_transform
from framework.polar_projected_code import boxplus, fwht, top_indices


class ConditionalProjectionCode:
    """Discover complete words from original observations; prefix scores only allocate conditional queries."""

    def __init__(self, code, prefix_list_size=64, right_list_size=128):
        started = time.perf_counter()
        if prefix_list_size < 1 or right_list_size < 1 or code.n < 4:
            raise ValueError("Require positive list budgets and polar length at least four")
        self.code, self.half = code, code.n // 2
        self.prefix_bits = int(np.count_nonzero(code.information < self.half))
        if not 0 < self.prefix_bits < code.payload_bits or self.prefix_bits > 16:
            raise ValueError("Require one to sixteen left payload bits and a nonempty right payload")
        if code.crc_bits and np.any(code.information[-code.crc_bits:] < self.half):
            raise ValueError("Root conditioning requires every CRC input in the right constituent")
        self.left = PolarCode(self.prefix_bits, self.half, crc_bits=0)
        self.right = PolarCode(code.payload_bits - self.prefix_bits, self.half, code.crc_bits, right_list_size)
        if not np.array_equal(self.left.information, code.information[code.information < self.half]):
            raise ValueError("Actual left information set differs from the proposed constituent")
        if not np.array_equal(self.right.information, code.information[code.information >= self.half] - self.half):
            raise ValueError("Actual right information set differs from the proposed constituent")
        self.prefix_list_size = min(int(prefix_list_size), 1 << self.prefix_bits)
        values = np.arange(1 << self.prefix_bits, dtype=np.uint32)
        self.prefixes = ((values[:, None] >> np.arange(self.prefix_bits - 1, -1, -1)) & 1).astype(np.uint8)
        self.left_words = self.left.encode(self.prefixes)
        padded = np.pad(self.prefixes, ((0, 0), (0, self.right.payload_bits)))
        u = np.zeros((len(values), self.half), np.uint8)
        if code.crc_bits:
            u[:, self.right.information[-code.crc_bits:]] = append_crc(padded, code.crc_bits)[:, -code.crc_bits:]
        self.crc_cosets = polar_transform(u)
        generator = self.left.encode(np.eye(self.prefix_bits, dtype=np.uint8)).T
        self.characters = generator @ (1 << np.arange(self.prefix_bits - 1, -1, -1))
        self.metadata = dict(payload_bits=code.payload_bits, n=code.n, crc_bits=code.crc_bits,
                             prefix_bits=self.prefix_bits, right_payload_bits=self.right.payload_bits,
                             prefix_list_size=self.prefix_list_size, right_list_size=self.right.list_size,
                             prefix_table_entries=len(values), fwht_additions=self.prefix_bits * len(values),
                             reusable_table_bytes=self.prefixes.nbytes + self.left_words.nbytes + self.crc_cosets.nbytes,
                             setup_seconds=time.perf_counter() - started,
                             scope="Supplied-pattern conditional discovery; no count action or unknown-pattern receiver")

    def prefix_scores(self, llr):
        pair_llr = boxplus(np.stack((llr[:self.half], llr[self.half:]), axis=1))
        return fwht(np.bincount(self.characters, weights=pair_llr / 2, minlength=1 << self.prefix_bits))

    def query(self, llr, truth=None):
        started = time.perf_counter()
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.code.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite original-channel LLR per code coordinate")
        if truth is not None:
            truth = np.asarray(truth)
            if truth.shape != (self.code.payload_bits,) or np.any((truth != 0) & (truth != 1)):
                raise ValueError("Truth observer requires one binary payload")
            truth = truth.astype(np.uint8)
        scores = self.prefix_scores(llr)
        selected = top_indices(scores, self.prefix_list_size)
        prefix_seconds = time.perf_counter() - started
        candidates, branches = [], []
        right_seconds = 0.0
        for prefix in selected:
            tick = time.perf_counter()
            conditional = llr[self.half:] + (1.0 - 2.0 * self.left_words[prefix]) * llr[:self.half]
            conditional *= 1.0 - 2.0 * self.crc_cosets[prefix]
            suffixes, _ = self.right.decode_list(conditional)
            elapsed = time.perf_counter() - tick
            right_seconds += elapsed
            if len(suffixes):
                prefixes = np.broadcast_to(self.prefixes[prefix], (len(suffixes), self.prefix_bits))
                candidates.append(np.concatenate((prefixes, suffixes), axis=1))
            branches.append(dict(prefix=int(prefix), prefix_score=float(scores[prefix]),
                                 candidates=len(suffixes), seconds=elapsed))
        tick = time.perf_counter()
        if candidates:
            payloads = np.concatenate(candidates)
            _, first = np.unique(payloads, axis=0, return_index=True)
            payloads = payloads[np.sort(first)]
            physical = (1.0 - 2.0 * self.code.encode(payloads)) @ llr / 2
            order = np.argsort(-physical, kind="stable")
            payloads, physical = payloads[order], physical[order]
        else:
            payloads = np.empty((0, self.code.payload_bits), np.uint8)
            physical = np.empty(0)
        readout_seconds = time.perf_counter() - tick
        meta = dict(seconds=time.perf_counter() - started, prefix_seconds=prefix_seconds, right_seconds=right_seconds,
                    readout_seconds=readout_seconds, branches=branches, physical_scores=physical.tolist(),
                    work=dict(prefix_scores=len(scores), right_decode_calls=len(selected),
                              right_llr_coordinates=len(selected) * self.half,
                              complete_candidates_before_deduplication=sum(b["candidates"] for b in branches),
                              complete_candidates=len(payloads), original_reencoded_symbols=len(payloads) * self.code.n),
                    score_scope="Exact original likelihood conditional on each left prefix; bounded per-prefix right SCL discovery")
        if truth is not None:
            index = int(truth[:self.prefix_bits] @ (1 << np.arange(self.prefix_bits - 1, -1, -1)))
            value = scores[index]
            rank = 1 + np.count_nonzero(scores > value) + np.count_nonzero(scores[:index] == value)
            retained = bool(index in selected)
            meta.update(truth_prefix_index=index, truth_prefix_rank=int(rank), truth_prefix_selected=retained,
                        truth_in_candidates=bool(np.any(np.all(payloads == truth, axis=1))),
                        truth_physical_score=float((1.0 - 2.0 * self.code.encode(truth)) @ llr / 2))
        return payloads, meta
