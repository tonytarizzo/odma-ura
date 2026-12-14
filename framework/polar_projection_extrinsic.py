"""One-pass exact projected-code extrinsics, followed by original-code SCL discovery."""

import time

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_projected_code import BinaryBasis, boxplus, fwht, integer


class DerivativeFactor:
    def __init__(self, generator, direction, max_rank=17):
        self.direction = int(direction)
        length = len(generator)
        if not 0 < self.direction < length:
            raise ValueError("A derivative direction must be a nonzero coordinate XOR mask")
        first = np.array([j for j in range(length) if j < (j ^ self.direction)], dtype=np.int64)
        self.pairs = np.stack((first, first ^ self.direction), axis=1)
        projected = generator[self.pairs[:, 0]] ^ generator[self.pairs[:, 1]]
        self.basis = BinaryBasis(integer(row) for row in projected)
        self.rank = len(self.basis.rows)
        if self.rank > max_rank:
            raise ValueError("Projected image exceeds the declared exact marginal table budget")
        self.characters = np.array([self.basis.express(integer(row)) for row in projected], dtype=np.int64)
        self.unique, self.inverse = np.unique(self.characters, return_inverse=True)
        values = np.arange(1 << self.rank, dtype=np.uint32)
        self.masks = np.empty((len(self.unique), len(values)), dtype=bool)
        for j, character in enumerate(self.unique):
            parity = values & np.uint32(character)
            for shift in (16, 8, 4, 2, 1):
                parity ^= parity >> shift
            self.masks[j] = parity & 1
        self.metadata = dict(direction=self.direction, rank=self.rank, pairs=len(first),
                             table_entries=len(values), unique_characters=len(self.unique),
                             fixed_parities=int(np.count_nonzero(self.characters == 0)), mask_bytes=self.masks.nbytes,
                             fwht_additions=self.rank * len(values),
                             subgroup_logsumexp_terms=int(np.count_nonzero(self.unique)) * len(values))

    def message(self, llr):
        started = time.perf_counter()
        parity_llr = boxplus(llr[self.pairs])
        coefficients = np.bincount(self.characters, weights=parity_llr / 2, minlength=1 << self.rank)
        scores = fwht(coefficients)
        projection_seconds = time.perf_counter() - started
        tick = time.perf_counter()
        posterior = np.empty(len(self.unique))
        for j, character in enumerate(self.unique):
            if character == 0:
                posterior[j] = np.inf
            else:
                mask = self.masks[j]
                posterior[j] = logsumexp(scores[~mask]) - logsumexp(scores[mask])
        cavity = posterior[self.inverse] - parity_llr
        marginal_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        result = np.empty(len(llr))
        finite = self.characters != 0
        for side in (0, 1):
            partner = llr[self.pairs[:, 1 - side]]
            outgoing = partner.copy()
            outgoing[finite] = boxplus(np.stack((cavity[finite], partner[finite]), axis=1))
            result[self.pairs[:, side]] = outgoing
        lift_seconds = time.perf_counter() - tick
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("Projected-code extrinsic calculation produced a nonfinite channel message")
        meta = dict(direction=self.direction, rank=self.rank, projection_seconds=projection_seconds,
                    marginal_seconds=marginal_seconds, lift_seconds=lift_seconds,
                    max_abs_message=float(np.max(np.abs(result))),
                    work=dict(table_entries=len(scores), fwht_additions=self.metadata["fwht_additions"],
                              subgroup_logsumexp_terms=self.metadata["subgroup_logsumexp_terms"],
                              lifted_messages=len(llr)))
        return result, meta


class ProjectionExtrinsicCode:
    """Average three exact supercode extrinsics once; the combination is an uncalibrated search surrogate."""

    def __init__(self, code, list_size=128):
        started = time.perf_counter()
        if code.n < 4 or not isinstance(list_size, (int, np.integer)) or list_size < 1:
            raise ValueError("Require polar length at least four and a positive integer list size")
        self.code = code
        self.decoder = PolarCode(code.payload_bits, code.n, code.crc_bits, list_size)
        if not np.array_equal(self.decoder.information, code.information):
            raise ValueError("The reconstruction decoder must use the actual information set")
        generator = code.encode(np.eye(code.payload_bits, dtype=np.uint8)).T
        directions = (code.n // 4, code.n // 2, 3 * code.n // 4)
        self.factors = [DerivativeFactor(generator, direction) for direction in directions]
        self.metadata = dict(payload_bits=code.payload_bits, code_length=code.n, list_size=self.decoder.list_size,
                             directions=list(directions), factors=[factor.metadata for factor in self.factors],
                             setup_seconds=time.perf_counter() - started,
                             mask_bytes=sum(factor.masks.nbytes for factor in self.factors),
                             table_entries=sum(factor.metadata["table_entries"] for factor in self.factors),
                             fwht_additions=sum(factor.metadata["fwht_additions"] for factor in self.factors),
                             rule="One original LLR plus the arithmetic mean of three leave-one-pair factor messages",
                             scope="Exact individual supercode marginals; dependent factor combination is not calibrated evidence")

    def messages(self, llr):
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.code.n,) or not np.all(np.isfinite(llr)):
            raise ValueError("Expected one finite LLR per original code coordinate")
        values, records = [], []
        for factor in self.factors:
            value, record = factor.message(llr)
            values.append(value)
            records.append(record)
        return np.array(values), records

    def query(self, llr, truth=None):
        started = time.perf_counter()
        llr = np.asarray(llr, dtype=float)
        if truth is not None:
            truth = np.asarray(truth)
            if truth.shape != (self.code.payload_bits,) or np.any((truth != 0) & (truth != 1)):
                raise ValueError("Truth observer requires one binary payload")
            truth = truth.astype(np.uint8)
        messages, factors = self.messages(llr)
        modified = llr + np.mean(messages, axis=0)
        message_seconds = time.perf_counter() - started
        tick = time.perf_counter()
        payloads, _ = self.decoder.decode_list(modified)
        scl_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        if len(payloads):
            _, first = np.unique(payloads, axis=0, return_index=True)
            payloads = payloads[np.sort(first)]
            physical = (1.0 - 2.0 * self.code.encode(payloads)) @ llr / 2
            order = np.argsort(-physical, kind="stable")
            payloads, physical = payloads[order], physical[order]
        else:
            physical = np.empty(0)
        readout_seconds = time.perf_counter() - tick
        meta = dict(seconds=time.perf_counter() - started, message_seconds=message_seconds, scl_seconds=scl_seconds,
                    readout_seconds=readout_seconds, factors=factors, physical_scores=physical.tolist(),
                    max_abs_llr_change=float(np.max(np.abs(modified - llr))),
                    work=dict(table_entries=sum(f["work"]["table_entries"] for f in factors),
                              fwht_additions=sum(f["work"]["fwht_additions"] for f in factors),
                              subgroup_logsumexp_terms=sum(f["work"]["subgroup_logsumexp_terms"] for f in factors),
                              lifted_messages=3 * self.code.n, scl_calls=1, complete_candidates=len(payloads),
                              original_reencoded_symbols=len(payloads) * self.code.n),
                    score_scope="One-pass dependent-supercode guidance; candidates reranked by original channel likelihood")
        if truth is not None:
            meta.update(truth_in_candidates=bool(np.any(np.all(payloads == truth, axis=1))),
                        truth_physical_score=float((1.0 - 2.0 * self.code.encode(truth)) @ llr / 2))
        return payloads, meta
