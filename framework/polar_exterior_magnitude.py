"""One-nuisance pattern conditioning from recipient-exterior magnitudes, followed by scalar proposal metrics."""

import math
import time

import numpy as np
from scipy.special import logsumexp

from framework.polar_one_outside import OneOutsideMarginal


def sum_tree(values, *, logarithmic=False):
    levels = [np.asarray(values, dtype=float)]
    width = levels[0].shape[-1]
    if width < 1 or width & (width-1):
        raise ValueError('Dyadic sums require a positive power-of-two width')
    while levels[-1].shape[-1] > 1:
        pairs = levels[-1].reshape(*levels[-1].shape[:-1], -1, 2)
        levels.append(np.logaddexp(pairs[..., 0], pairs[..., 1]) if logarithmic else pairs.sum(-1))
    return levels


def exterior_sums(tree, excluded):
    """Sum only nodes with no excluded descendant; numerical values on erased leaves cannot enter the result."""
    rows, width = tree[0].shape
    keys = np.unique(np.asarray(excluded, dtype=np.int64))
    result = np.zeros(rows)
    if np.any(keys < 0) or np.any(keys >= rows*width):
        raise ValueError('Excluded coordinate outside the field tree')
    for values in tree[:-1]:
        parents, starts, counts = np.unique(keys//2, return_index=True, return_counts=True)
        siblings = keys[starts[counts == 1]] ^ 1
        np.add.at(result, siblings//width, values.ravel()[siblings])
        keys, width = parents, width//2
    untouched = np.ones(rows, dtype=bool)
    untouched[keys] = False
    result[untouched] = tree[-1][untouched, 0]
    return result


def inactive_logmass(logweights, active_keys, rows):
    """Positive log-sum over the inactive-pattern complement; never form 1 minus active mass."""
    tree = sum_tree(logweights, logarithmic=True)
    width = len(logweights)
    keys = np.unique(np.asarray(active_keys, dtype=np.int64))
    if np.any(keys < 0) or np.any(keys >= rows*width):
        raise ValueError('Active-pattern key outside the declared rows')
    result = np.full(rows, -np.inf)
    for values in tree[:-1]:
        parents, starts, counts = np.unique(keys//2, return_index=True, return_counts=True)
        siblings = keys[starts[counts == 1]] ^ 1
        np.logaddexp.at(result, siblings//width, values[siblings % width])
        keys, width = parents, width//2
    untouched = np.ones(rows, dtype=bool)
    untouched[keys] = False
    result[untouched] = tree[-1][0]
    return result


class ExteriorMagnitude(OneOutsideMarginal):
    """Exact pattern posterior for a fixed correct-cancellation hypothesis; inside-support factors remain a surrogate."""

    def __init__(self, model, noise_var):
        super().__init__(model, noise_var)
        self.raw_key, self.tree = None, []
        self.tree_builds = self.tree_hits = self.full_field_entries = 0
        self.full_field_seconds = self.exterior_seconds = self.inactive_seconds = 0.
        self.max_tree_bytes = self.tree_bytes = 0

    def prepare(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (self.model.n,) or not np.isfinite(raw).all():
            raise ValueError('Require the full raw physical residual, without outside-mean subtraction')
        key = raw.tobytes()
        if key == self.raw_key:
            self.tree_hits += 1
            return raw
        started = time.perf_counter()
        self.tree = []
        z = abs(self.model.amplitudes*raw[self.model.positions]/self.noise_var)
        fields = z + np.log1p(np.exp(-2*z)) - math.log(2) - self.model.amplitudes**2/(2*self.noise_var)
        if not np.isfinite(fields).all():
            raise FloatingPointError('Nonfinite folded-normal source field')
        self.tree = sum_tree(fields)
        if any(not np.isfinite(level).all() for level in self.tree):
            raise FloatingPointError('Nonfinite dyadic source sum')
        self.raw_key = key
        self.tree_bytes = sum(level.nbytes for level in self.tree)
        self.max_tree_bytes = max(self.max_tree_bytes, self.tree_bytes)
        self.tree_builds += 1
        self.full_field_entries += self.model.positions.size
        self.full_field_seconds += time.perf_counter()-started
        return raw

    def incidence(self, pattern):
        if not isinstance(pattern, (int, np.integer)) or not 0 <= pattern < self.model.p:
            raise ValueError('Require a valid integer target pattern')
        resources = self.model.positions[pattern]
        degrees = self.indptr[resources+1]-self.indptr[resources]
        slots = np.arange(int(degrees.max()))
        valid = slots[None, :] < degrees[:, None]
        offsets = self.indptr[resources, None]+slots[None, :]
        flat = self.order[np.minimum(offsets, len(self.order)-1)]
        return flat, valid

    def pattern_posterior(self, pattern, raw):
        self.prepare(raw)
        started = time.perf_counter()
        flat, valid = self.incidence(pattern)
        scores = exterior_sums(self.tree, flat[valid])
        if scores[pattern] != 0.:
            raise AssertionError('Same-pattern nuisance must have exactly zero exterior score')
        logprior = self._remaining_logmass(float(1 << self.model.b), self.pattern_counts)
        unnormalized = logprior+scores
        normalizer = float(logsumexp(unnormalized))
        if not np.isfinite(normalizer):
            raise FloatingPointError('Empty or nonfinite outside pattern law')
        self.exterior_seconds += time.perf_counter()-started
        return unnormalized-normalizer, scores, normalizer

    def conditional_components(self, pattern, raw):
        logweights, scores, normalizer = self.pattern_posterior(pattern, raw)
        shifts, logmass = super().components(self.model.positions[pattern])
        flat, valid = self.incidence(pattern)
        nuisance = flat//self.model.code.n
        count = nuisance.shape[1]
        adjustment = scores[nuisance]-normalizer
        logmass[:, 1:1+count] += adjustment
        logmass[:, 1+count:] += adjustment
        started = time.perf_counter()
        row = np.broadcast_to(np.arange(self.model.code.n)[:, None], nuisance.shape)
        active_keys = (row*self.model.p+nuisance)[valid]
        logmass[:, 0] = inactive_logmass(logweights, active_keys, self.model.code.n)
        self.inactive_seconds += time.perf_counter()-started
        return shifts, logmass, logweights

    def llr(self, pattern, raw, *, outside_count=2):
        started = time.perf_counter()
        if outside_count != 2:
            raise ValueError('This construction requires one tagged word and exactly one nuisance word (h=2)')
        shifts, logmass, _ = self.conditional_components(pattern, raw)
        local = np.asarray(raw)[self.model.positions[pattern]]
        amplitude = self.model.amplitudes[pattern]
        common = logmass-np.square(shifts)/(2*self.noise_var)
        plus = logsumexp(common+(local-amplitude)[:, None]*shifts/self.noise_var, axis=1)
        minus = logsumexp(common+(local+amplitude)[:, None]*shifts/self.noise_var, axis=1)
        result = 2*amplitude*local/self.noise_var+plus-minus
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite exterior-conditioned scalar LLR')
        self.llr_calls += 1
        self.components_evaluated += 2*int(np.isfinite(logmass).sum())
        self.mixture_seconds += time.perf_counter()-started
        return result

    def stats(self):
        return {**super().stats(), 'tree_builds':self.tree_builds, 'tree_hits':self.tree_hits,
                'full_field_entries':self.full_field_entries, 'full_field_seconds':self.full_field_seconds,
                'exterior_seconds':self.exterior_seconds, 'inactive_seconds':self.inactive_seconds,
                'tree_bytes':self.tree_bytes, 'maximum_tree_bytes':self.max_tree_bytes,
                'latest_raw_key_bytes':0 if self.raw_key is None else len(self.raw_key),
                'numerical_scope':'Only recipient-disjoint dyadic nodes contribute; inactive mixture mass uses positive log sums.'}
