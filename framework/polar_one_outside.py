"""Exact one-coordinate IID outside-source densities, used as a product-channel proposal surrogate."""

import math
import time

import numpy as np
from scipy.special import logsumexp


class OneOutsideMarginal:
    """One unknown nuisance word plus physical Gaussian noise; no joint-posterior or independence claim."""

    def __init__(self, model, noise_var):
        started = time.perf_counter()
        if not np.isfinite(noise_var) or noise_var <= 0:
            raise ValueError("Require positive finite physical noise variance")
        self.model, self.noise_var = model, float(noise_var)
        if model.positions.size > np.iinfo(np.int32).max:
            raise ValueError("Reverse-index flat entries exceed the declared int32 limit")
        self.order = np.argsort(model.positions.ravel(), kind="stable").astype(np.int32)
        self.indptr = np.r_[0, np.cumsum(np.bincount(model.positions.ravel(), minlength=model.n))]
        self.max_degree = int(np.diff(self.indptr).max())
        self.constant = np.asarray([key == 0 for key in model.keys])
        self.pattern_counts = np.zeros(model.p, dtype=np.int64)
        self.positive_counts = np.zeros(model.positions.shape, dtype=np.int32)
        self.ids, self.bank_key = set(), b""
        self.bank_seconds = self.mixture_seconds = 0.
        self.components_evaluated = self.llr_calls = self.encoded_bank_words = 0
        self.setup_seconds = time.perf_counter() - started

    def extend(self, ids):
        started = time.perf_counter()
        ids = list(ids)
        if any(not isinstance(word, (int, np.integer)) for word in ids):
            raise ValueError("Outside-bank IDs must be integers")
        fresh = sorted(set(map(int, ids)) - self.ids)
        for word in fresh:
            self.model.split(word)
        if len(self.ids) + len(fresh) >= 1 << self.model.B:
            raise ValueError("Require a nonempty source complement")
        if len(self.ids) + len(fresh) > np.iinfo(np.int32).max:
            raise ValueError("Bank component counts exceed the declared int32 limit")
        for word in fresh:
            pattern, symbols = self.model.symbols(word)
            self.pattern_counts[pattern] += 1
            self.positive_counts[pattern] += symbols > 0
        self.ids.update(fresh)
        width = (self.model.B + 7) // 8
        self.bank_key = b"".join(word.to_bytes(width, "big") for word in sorted(self.ids))
        self.encoded_bank_words += len(fresh)
        self.bank_seconds += time.perf_counter() - started
        return fresh

    @staticmethod
    def _remaining_logmass(base, removed):
        base, removed = np.broadcast_arrays(np.asarray(base, dtype=float), np.asarray(removed, dtype=np.int64))
        if np.any(removed < 0) or np.any(removed > base):
            raise AssertionError("Source-component exclusion is negative")
        result = np.full(base.shape, -np.inf)
        valid = base > removed
        result[valid] = np.log(base[valid]) + np.log1p(-removed[valid] / base[valid])
        return result

    def components(self, resources):
        """Padded shifts and log multiplicities; remove each distinct bank word once, independent of accepted counts."""
        resources = np.asarray(resources)
        if resources.ndim != 1 or not np.issubdtype(resources.dtype, np.integer):
            raise ValueError("Require one-dimensional integer resource indices")
        if np.any(resources < 0) or np.any(resources >= self.model.n) or not len(resources):
            raise ValueError("Resource index outside the physical observation")
        degree = self.indptr[resources + 1] - self.indptr[resources]
        slots = np.arange(int(degree.max()))
        valid = slots[None, :] < degree[:, None]
        offsets = self.indptr[resources, None] + slots[None, :]
        flat = self.order[np.minimum(offsets, len(self.order) - 1)]
        pattern, coordinate = flat // self.model.code.n, flat % self.model.code.n
        amplitude = self.model.amplitudes[pattern, coordinate]
        positive = self.positive_counts[pattern, coordinate].astype(np.int64)
        negative = self.pattern_counts[pattern] - positive
        full = float(1 << self.model.b)
        plus_base = np.where(self.constant[coordinate], full, full / 2)
        minus_base = np.where(self.constant[coordinate], 0., full / 2)
        logplus = self._remaining_logmass(plus_base, positive)
        logminus = self._remaining_logmass(minus_base, negative)
        logplus[~valid] = logminus[~valid] = -np.inf
        active_bank = np.where(valid, self.pattern_counts[pattern], 0).sum(1)
        zero_removed = len(self.ids) - active_bank
        logzero = self._remaining_logmass((self.model.p - degree) * full, zero_removed)
        shifts = np.concatenate((np.zeros((len(resources), 1)), amplitude, -amplitude), axis=1)
        logmass = np.concatenate((logzero[:, None], logplus, logminus), axis=1)
        return shifts, logmass

    def log_density(self, resources, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (len(resources),) or not np.isfinite(values).all():
            raise ValueError("Require one finite density argument per resource")
        shifts, logmass = self.components(resources)
        terms = logmass - np.square(values[:, None] - shifts) / (2 * self.noise_var)
        normalizer = math.log((1 << self.model.B) - len(self.ids)) + .5 * math.log(2 * math.pi * self.noise_var)
        return logsumexp(terms, axis=1) - normalizer

    def llr(self, pattern, raw_local, *, outside_count=2):
        started = time.perf_counter()
        if outside_count != 2:
            raise ValueError("This provider is frozen to one tagged word and one outside nuisance word (h=2)")
        if not isinstance(pattern, (int, np.integer)) or not 0 <= pattern < self.model.p:
            raise ValueError("Require a valid integer target pattern")
        raw = np.asarray(raw_local, dtype=np.float64)
        if raw.shape != (self.model.code.n,) or not np.isfinite(raw).all():
            raise ValueError("Require raw local physical residual, with no outside-mean subtraction")
        shifts, logmass = self.components(self.model.positions[pattern])
        amplitude = self.model.amplitudes[pattern]
        # Factor out N(raw +/- a;0,noise); positive component masses avoid density subtraction.
        common = logmass - np.square(shifts) / (2 * self.noise_var)
        plus = logsumexp(common + (raw - amplitude)[:, None] * shifts / self.noise_var, axis=1)
        minus = logsumexp(common + (raw + amplitude)[:, None] * shifts / self.noise_var, axis=1)
        result = 2 * amplitude * raw / self.noise_var + plus - minus
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite one-outside marginal LLR")
        self.components_evaluated += 2 * int(np.isfinite(logmass).sum())
        self.llr_calls += 1
        self.mixture_seconds += time.perf_counter() - started
        return result

    def stats(self):
        arrays = self.order.nbytes + self.indptr.nbytes + self.constant.nbytes
        arrays += self.pattern_counts.nbytes + self.positive_counts.nbytes
        return dict(setup_seconds=self.setup_seconds, bank_seconds=self.bank_seconds, mixture_seconds=self.mixture_seconds,
                    encoded_bank_words=self.encoded_bank_words, bank_size=len(self.ids), llr_calls=self.llr_calls,
                    gaussian_components_evaluated=self.components_evaluated, persistent_array_bytes=arrays,
                    bank_key_bytes=len(self.bank_key), reverse_index_bytes=self.order.nbytes + self.indptr.nbytes,
                    reverse_index_entries=len(self.order), max_resource_degree=self.max_degree,
                    max_padded_components_per_llr=2*self.model.code.n*(1+2*self.max_degree))
