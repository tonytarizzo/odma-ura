"""Exact raw-data evidence for one fixed CRC/polar supercode, used only as a pattern-ranking surrogate."""

import hashlib
import time

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode


def _logcosh(values):
    return np.logaddexp(values, -values) - np.log(2.)


def _fwht_rows(values):
    result = values.copy()
    width = 1
    while width < result.shape[1]:
        view = result.reshape(len(result), -1, 2 * width)
        left, right = view[:, :, :width].copy(), view[:, :, width:].copy()
        view[:, :, :width], view[:, :, width:] = left + right, left - right
        width *= 2
    return result


def _raw_scores(fields, energies, characters, rank):
    """Uniform derivative image and independent pair-kernel bits, except the fixed original bit c[0]=0."""
    half = fields.shape[1] // 2
    left, right = fields[:, :half], fields[:, half:]
    parity = np.sign(left) * np.sign(right) * np.minimum(np.abs(left), np.abs(right))
    parity += .5 * (np.log1p(np.exp(-2 * np.abs(left + right))) - np.log1p(np.exp(-2 * np.abs(left - right))))
    parity[:, 0] = right[:, 0]
    independent = fields[:, 0] + _logcosh(fields[:, 1:]).sum(axis=1) - energies
    coefficients = np.zeros((len(fields), 1 << rank))
    np.add.at(coefficients, (np.arange(len(fields))[:, None], characters[None, :]), parity)
    table = _fwht_rows(coefficients)
    correction = logsumexp(table, axis=1) - rank * np.log(2.) - _logcosh(parity).sum(axis=1)
    return independent + correction, independent


class PatternEvidence:
    """Rank all patterns under C''={c:D8c in D8C, c[0]=0}, dimension266; no occupancy calibration."""

    def __init__(self, code, batch_size=128):
        started = time.perf_counter()
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("Require a positive integer batch size")
        if (code.payload_bits, code.n, code.crc_bits) != (87, 512, 16):
            raise ValueError("PatternEvidence is frozen to the original b87/Nc512/CRC16 code")
        self.code, self.batch_size = code, int(batch_size)
        self.encoded_basis = code.encode(np.eye(87, dtype=np.uint8))
        reference = PolarCode(87, 512, 16).encode(np.eye(87, dtype=np.uint8))
        if not np.array_equal(self.encoded_basis, reference) or np.any(code.encode(np.zeros(87, dtype=np.uint8))):
            raise ValueError("PatternEvidence requires the unchanged original linear CRC/polar encoder")
        generator = self.encoded_basis.T
        derivative = generator[:256] ^ generator[256:]
        expected = PolarCode(11, 256, 0).encode(np.eye(11, dtype=np.uint8)).T
        if not np.array_equal(derivative[:, :11], expected) or np.any(derivative[:, 11:]):
            raise ValueError("Expected the exact rank11 D8 payload image")
        if not np.array_equal(np.flatnonzero(~np.any(generator, axis=1)), [0]):
            raise ValueError("Expected exactly the fixed code coordinate c[0]=0")
        if np.any(np.all(generator[1:256] == generator[257:], axis=1)):
            raise ValueError("Expected full binary local images for the other255 coordinate pairs")
        self.characters = derivative[:, :11].astype(np.int64) @ (1 << np.arange(11))
        unique, repetitions = np.unique(self.characters, return_counts=True)
        if len(unique) != 64 or np.any(repetitions != 4):
            raise ValueError("Expected64 derivative characters repeated four times")
        self.metadata = {"rank": 11, "projected_words": 2048, "relaxed_dimension": 266,
                         "independent_control_dimension": 511, "fixed_coordinate": 0,
                         "retained_constraints_beyond_control": 245, "relaxed_original_constraints": 179,
                         "generator_sha256": hashlib.sha256(self.encoded_basis.tobytes()).hexdigest(),
                         "setup_seconds": time.perf_counter() - started}

    def scores(self, model, residual, variance, nuisance_mean):
        """Return code log-BF, fixed-bit independent log-BF, and charged work for all model patterns."""
        started = time.perf_counter()
        residual, nuisance_mean = np.asarray(residual, dtype=float), np.asarray(nuisance_mean, dtype=float)
        if residual.shape != (model.n,) or nuisance_mean.shape != (model.n,):
            raise ValueError("Residual and nuisance mean must have the complete physical observation shape")
        if not np.isfinite(residual).all() or not np.isfinite(nuisance_mean).all():
            raise ValueError("Residual and nuisance mean must be finite")
        if np.ndim(variance) != 0 or not np.isfinite(variance) or variance <= 0:
            raise ValueError("Require the declared positive scalar Gaussian nuisance variance")
        if (model.code.payload_bits, model.code.n, model.code.crc_bits) != (87, 512, 16):
            raise ValueError("Model encoder differs from the frozen evidence code")
        if not np.array_equal(model.code.encode(np.eye(87, dtype=np.uint8)), self.encoded_basis):
            raise ValueError("Model encoder differs from the frozen evidence code")
        centered = residual - nuisance_mean
        code_bf, independent_bf = np.empty(model.p), np.empty(model.p)
        gather_seconds = score_seconds = 0.
        for start in range(0, model.p, self.batch_size):
            stop = min(model.p, start + self.batch_size)
            t0 = time.perf_counter()
            amplitudes = model.amplitudes[start:stop]
            fields = amplitudes * centered[model.positions[start:stop]] / variance
            energies = np.square(amplitudes).sum(axis=1) / (2 * variance)
            if not np.isfinite(fields).all():
                raise ValueError("Gaussian fields overflowed; no evidence score was substituted")
            gather_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            code_bf[start:stop], independent_bf[start:stop] = _raw_scores(fields, energies, self.characters, 11)
            score_seconds += time.perf_counter() - t0
        meta = {**self.metadata, "patterns_scored": model.p, "batch_size": self.batch_size,
                "batch_count": (model.p + self.batch_size - 1) // self.batch_size,
                "gather_seconds": gather_seconds, "score_seconds": score_seconds,
                "seconds": time.perf_counter() - started, "fwht_additions": model.p * 11 * 2048,
                "table_entries_evaluated": model.p * 2048, "physical_entries_gathered": model.p * 512,
                "largest_score_table_bytes": min(model.p, self.batch_size) * 2048 * 8,
                "output_array_bytes": code_bf.nbytes + independent_bf.nbytes,
                "scope": "Exact relaxed-source evidence under declared independent Gaussian nuisance; uncalibrated original-model ranking"}
        return code_bf, independent_bf, meta
