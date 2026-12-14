"""DEC-38 native stage with estimated packet counts by energy class.

Condition on a tagged report in class c. The other reports have fixed class
counts (extended to fractional weights), independent placements within class,
and uniform payloads. Add their class-specific means and variances before the
Gaussian approximation. Approximate placement laws use two held-out score
passes like DEC-38. They are not independent observations of the load.
"""
import hashlib
import math
import time

import numpy as np

from framework.polar_conditional_serial import _occupancy
from framework.polar_tractable import Work


def _masses(left):
    # An estimated total can undershoot, and SIC can subtract a false report.
    # Regularize the class mix by half a report per class, never a hard cap.
    mass = np.maximum(left, 0.) + .5
    return left.sum(axis=-1, keepdims=True) * mass / mass.sum(axis=-1, keepdims=True)


class _Moments:
    def __init__(self, model, groups, residual, noise, left, scalar):
        self.model, self.noise = model, noise
        self.fixed = np.asarray(model.keys, dtype=object) == 0
        self.sizes = np.bincount(groups)
        self.marked = np.zeros(3, dtype=int)
        self.known_mean = np.zeros((3, model.n))
        self.known_energy = np.zeros((3, model.n))
        masses, nuisance = _masses(left), _masses(left - np.eye(3))
        self.ranks = np.empty(model.p)
        for tagged in (False, True):
            scores = np.empty((model.p, 8))
            for c in range(3):
                members = np.flatnonzero(groups == c)
                for start in range(0, len(members), 128):
                    p = members[start:start+128]
                    at, a = model.positions[p], model.amplitudes[p]
                    mu, v = self.channel(p, c, nuisance[c]) if tagged else (0., scalar[c])
                    field = a * (residual[at] - mu) / v
                    terms = np.logaddexp(field, -field) - math.log(2.)
                    terms[:, self.fixed] = field[:, self.fixed]
                    terms -= a*a / (2*v)
                    full = terms.sum(axis=1)
                    keys = 8*np.arange(len(p))[:, None] + at % 8
                    held = np.bincount(keys.ravel(), weights=terms.ravel(), minlength=8*len(p)).reshape(-1, 8)
                    scores[p] = full[:, None] - held
                    self.ranks[p] = full + math.log(masses[c] / self.sizes[c])

            self.pi = np.empty_like(scores)
            self.sums = np.empty((3, 8))
            self.mean = np.zeros_like(self.known_mean)
            self.energy = np.zeros_like(self.known_energy)
            for c in range(3):
                members = np.flatnonzero(groups == c)
                # Half a uniform placement of mass keeps the free distribution
                # defined even if nearly all its soft activity is cancelled.
                self.pi[members] = _occupancy(scores[members], masses[c]) + .5 / len(members)
                self.sums[c] = self.pi[members].sum(axis=0)
                for start in range(0, len(members), 128):
                    p = members[start:start+128]
                    at, a = model.positions[p], model.amplitudes[p]
                    w = self.pi[p[:, None], at % 8]
                    self.energy[c] += np.bincount(at.ravel(), weights=(w*a*a).ravel(), minlength=model.n)
                    i = self.fixed
                    self.mean[c] += np.bincount(at[:, i].ravel(), weights=(w[:, i]*a[:, i]).ravel(), minlength=model.n)

    def identify(self, p, c):
        # Each round's queue contains distinct placements. Repeats may return next round.
        at, a = self.model.positions[p], self.model.amplitudes[p]
        w = self.pi[p, at % 8]
        self.mean[c, at] -= w*a*self.fixed
        self.energy[c, at] -= w*a*a
        self.known_mean[c, at] += a*self.fixed
        self.known_energy[c, at] += a*a
        self.marked[c] += 1
        self.sums[c] -= self.pi[p]

    def channel(self, p, tag, nuisance):
        """For a fresh tag, each tagged or cancelled placement keeps its IID repeat mass 1/P_c."""
        at, a = self.model.positions[p], self.model.amplitudes[p]
        fold = at % 8
        mu, variance = 0., self.noise
        for c, count in enumerate(nuisance):
            total = self.sizes[c]
            extra = int(c == tag)
            marked = self.marked[c] + extra
            w = self.pi[np.expand_dims(p, -1), fold] if extra else 0.
            scale = (1 - marked/total) / (self.sums[c, fold] - w) if marked < total else 0.
            own = extra/total - scale*w
            mean = self.known_mean[c, at]/total + scale*self.mean[c, at] + own*a*self.fixed
            second = self.known_energy[c, at]/total + scale*self.energy[c, at] + own*a*a
            mu = mu + count * mean
            variance = variance + count * (second - mean*mean)
        if not np.isfinite(variance).all() or np.any(variance < self.noise - 1e-13):
            raise ArithmeticError("Invalid class-conditioned chip variance")
        return mu, variance


def native(scenario, class_counts):
    """Same queue length, serial/batch switch, CRC rule and stopping as DEC-38."""
    started = time.perf_counter()
    model, residual = scenario.model, scenario.y.copy()
    left = np.asarray(class_counts, dtype=float).copy()
    if left.shape != (3,) or not np.isfinite(left).all() or np.any(left < 0) or left.sum() != scenario.k:
        raise ValueError("Expected three nonnegative estimated class counts summing to scenario.k")
    groups = 3*np.arange(model.p) // model.p
    sizes = np.bincount(groups, minlength=3)
    if min(sizes) < 2:
        raise ValueError("Need at least two placements per class")
    energy = np.bincount(groups, weights=model.pattern_energy) / sizes
    work, accepted, discovered, rounds = Work(model), {}, set(), []
    calls = high_rounds = 0
    for step in range(30):
        h = scenario.k - len(accepted)
        if h == 0:
            break
        density = model.code.n / model.n
        high = h > 1 and (density == 1 or -(h - 1)*math.log1p(-density) >= math.log(2.))
        nuisance = _masses(left - np.eye(3))
        scalar = scenario.noise_var + nuisance @ energy / model.n
        if high:
            high_rounds += 1
            moments = _Moments(model, groups, residual, scenario.noise_var, left, scalar)
            queue = np.argsort(-moments.ranks, kind="stable")[:h + 5]
        else:
            queue = work.patterns(residual, h + 5)
        current = []
        for p in queue:
            c, at = groups[p], model.positions[p]
            mu, v = moments.channel(p, c, nuisance[c]) if high else (0., scalar[c])
            llr = 2 * model.amplitudes[p] * (residual[at] - mu) / v
            payloads, _ = model.code.decode_list(llr)
            calls += 1
            words = [model.word(p, u) for u in payloads]
            discovered.update(words)
            if words and words[0] not in accepted:
                word = words[0]
                accepted[word] = step
                current.append(word)
                left[c] -= 1
                if high:
                    residual[at] -= model.symbols(word)[1]
                    moments.identify(p, c)
                    if len(accepted) < scenario.k:
                        nuisance = _masses(left - np.eye(3))
                if len(accepted) == scenario.k:
                    break
        rounds.append(len(current))
        if not current:
            break
        if not high:
            for word in current:
                p, values = model.symbols(word)
                residual[model.positions[p]] -= values
    return accepted, dict(calls=calls, rounds=rounds, held_rounds=high_rounds, seconds=time.perf_counter()-started,
                          valid_ids=sorted(discovered), residual_sha256=hashlib.sha256(residual.tobytes()).hexdigest())
