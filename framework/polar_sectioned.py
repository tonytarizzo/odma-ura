"""Eight polar constituents coupled by the existing CRC; exact contractions of rounded positive factors."""

from fractions import Fraction
import time

import numpy as np

from baselines.polar import append_crc, PolarCode
from framework.polar_tractable import bits, integer


PRECISION = 128


def walsh(values):
    values = np.asarray(values, dtype=object).copy()
    width = 1
    while width < len(values):
        view = values.reshape(-1, 2 * width)
        left, right = view[:, :width].copy(), view[:, width:].copy()
        view[:, :width], view[:, width:] = left + right, left - right
        width *= 2
    return values


class SectionCode:
    def __init__(self, b=87, crc=16, dims=(13, 13, 13, 13, 13, 13, 13, 12), length=64):
        if not isinstance(b, (int, np.integer)) or b < 1 or not isinstance(crc, (int, np.integer)) or crc < 1:
            raise ValueError("Require a positive payload and an explicit supported CRC")
        if not isinstance(length, (int, np.integer)):
            raise ValueError("Section length must be an integer")
        if not dims or any(not isinstance(k, (int, np.integer)) or k < 1 for k in dims) or sum(dims) != b + crc:
            raise ValueError("Positive section dimensions must partition payload plus CRC bits")
        self.payload_bits, self.crc_bits, self.dims = int(b), int(crc), tuple(map(int, dims))
        self.parents = [PolarCode(k, length, 0, 128) for k in self.dims]
        append_crc(np.zeros(self.payload_bits, dtype=np.uint8), self.crc_bits)
        self.n, self.offset = int(length) * len(self.dims), np.cumsum([0, *self.dims])

    def encode(self, payload):
        payload = np.asarray(payload)
        if payload.ndim < 1 or payload.shape[-1] != self.payload_bits or np.any((payload != 0) & (payload != 1)):
            raise ValueError("Expected binary payloads with the configured final dimension")
        full = append_crc(payload, self.crc_bits)
        return np.concatenate([code.encode(full[..., self.offset[j]:self.offset[j + 1]])
                               for j, code in enumerate(self.parents)], axis=-1)


class Interface:
    def __init__(self, code):
        self.code, self.rank = code, code.crc_bits
        self.q = 1 << self.rank
        crc = append_crc(np.eye(code.payload_bits, dtype=np.uint8), self.rank)[:, -self.rank:]
        check = np.concatenate([crc.T, np.eye(self.rank, dtype=np.uint8)], axis=1)
        self.tables = []
        for j, parent in enumerate(code.parents):
            inputs = np.asarray([bits(v, parent.payload_bits) for v in range(1 << parent.payload_bits)])
            syndromes = inputs @ check[:, code.offset[j]:code.offset[j + 1]].T % 2
            self.tables.append({"inputs": inputs, "signs": 1 - 2 * parent.encode(inputs).astype(float),
                                "syndromes": np.asarray([integer(v) for v in syndromes], dtype=int)})

    def query(self, llr, input_llr=None):
        started = time.perf_counter()
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.code.n,) or not np.isfinite(llr).all():
            raise ValueError("Expected finite output LLRs for every encoded coordinate")
        if input_llr is not None:
            input_llr = np.asarray(input_llr, dtype=float)
            if input_llr.shape != (self.code.payload_bits + self.rank,) or not np.isfinite(input_llr).all():
                raise ValueError("Expected finite input LLRs for every payload and CRC coordinate")
        local, spectra, shifts, relative_error = [], [], [], 0.
        width = self.code.parents[0].n
        for j, table in enumerate(self.tables):
            logw = table["signs"] @ llr[j * width:(j + 1) * width] / 2
            if input_llr is not None:
                logw += ((1 - 2 * table["inputs"].astype(float))
                         @ input_llr[self.code.offset[j]:self.code.offset[j + 1]] / 2)
            shift = float(logw.max())
            floating = np.exp(logw - shift)
            if not np.all(floating > 0):
                raise ArithmeticError("Local factor underflow; cannot certify support")

            def rounded(value):
                numerator, denominator = float(value).as_integer_ratio()
                return ((numerator << PRECISION) + denominator // 2) // denominator

            weights = np.asarray([rounded(value) for value in floating], dtype=object)
            if any(value == 0 for value in weights):
                raise ArithmeticError("Quantization loses source support")
            relative_error = max(relative_error, 1 / (2 * int(min(weights)) - 1))
            syndromes = np.zeros(self.q, dtype=object)
            np.add.at(syndromes, table["syndromes"], weights)
            local.append(weights)
            spectra.append(walsh(syndromes))
            shifts.append(shift)
        suffix = [None] * (len(local) + 1)
        suffix[-1] = np.zeros(self.q, dtype=object)
        suffix[-1][0] = 1
        product = np.ones(self.q, dtype=object)
        for j in reversed(range(len(local))):
            product *= spectra[j]
            inverse = walsh(product)
            assert all(value % self.q == 0 for value in inverse)
            suffix[j] = inverse // self.q
            assert all(value >= 0 for value in suffix[j])
        normalizer = int(suffix[0][0])
        assert normalizer > 0
        shift_bits = max(0, normalizer.bit_length() - 53)
        logz = np.log(float(normalizer >> shift_bits)) + shift_bits * np.log(2)
        logz += sum(shifts) - (PRECISION * len(local) + self.code.payload_bits) * np.log(2)
        return {"local": local, "suffix": suffix, "logz": float(logz), "shifts": shifts,
                "quantization_relative_error": relative_error, "seconds": time.perf_counter() - started,
                "maximum_integer_bits": max(value.bit_length() for value in product)}

    def conditional(self, query, j, remainder):
        weights = query["local"][j] * query["suffix"][j + 1][remainder ^ self.tables[j]["syndromes"]]
        total = sum(weights)
        assert total == query["suffix"][j][remainder] and total > 0
        maximum = max(weights)
        probabilities = np.asarray([int(value) / int(maximum) for value in weights], dtype=float)
        probabilities /= probabilities.sum()
        if any(value > 0 and probability == 0 for value, probability in zip(weights, probabilities)):
            raise ArithmeticError("Conditional float conversion loses source support")
        return probabilities

    def sample(self, query, count, seed):
        started = time.perf_counter()
        if not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("Require a positive integer sample count")
        rng = np.random.default_rng(seed)
        remainder = np.zeros(count, dtype=int)
        selected = np.zeros((count, self.code.payload_bits + self.rank), dtype=np.uint8)
        for j, table in enumerate(self.tables):
            next_remainder = remainder.copy()
            for rem in np.unique(remainder):
                rows = np.flatnonzero(remainder == rem)
                probabilities = self.conditional(query, j, int(rem))
                choice = rng.choice(len(probabilities), size=len(rows), p=probabilities)
                selected[rows, self.code.offset[j]:self.code.offset[j + 1]] = table["inputs"][choice]
                next_remainder[rows] = rem ^ table["syndromes"][choice]
            remainder = next_remainder
        assert not np.any(remainder)
        payload = selected[:, :self.code.payload_bits]
        assert np.array_equal(selected, append_crc(payload, self.rank))
        return payload, time.perf_counter() - started

    def target_probability(self, payload, query):
        """Observer-only exact rational mass under the rounded-factor law; float sampling remains numerical."""
        payload = np.asarray(payload)
        if payload.shape != (self.code.payload_bits,) or np.any((payload != 0) & (payload != 1)):
            raise ValueError("Expected one binary payload with the configured length")
        full = append_crc(payload, self.rank)
        numerator = 1
        for j in range(len(self.tables)):
            index = integer(full[self.code.offset[j]:self.code.offset[j + 1]])
            numerator *= int(query["local"][j][index])
        return Fraction(numerator, int(query["suffix"][0][0]))
