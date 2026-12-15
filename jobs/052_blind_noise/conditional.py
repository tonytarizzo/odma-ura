"""Penalized Bernoulli projection for class totals observed with additive noise."""
from collections import Counter
from copy import copy
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from blind import N, Projected, feedback, radio, waveforms
from code_design import run as first
import occupancy_model
from residual import subtract


def tilt(logits, measured, variance):
    """The unique minimizer has fitted mass = measured - variance * change in log odds."""
    if variance <= 0.:
        raise ValueError("Expected a positive measurement variance")
    def residual(t):
        return expit(logits+t).sum()+variance*t-measured
    return brentq(residual, (measured-len(logits))/variance-1., measured/variance+1., xtol=1.e-11)


def run(obs, frame, update=False):
    m = obs.model
    r = len(m.meter)
    energy, labels = np.unique(m.pattern_energy, return_inverse=True)
    site = m.positions[:, 0]
    cls = np.empty(r, int)
    cls[site] = labels
    if not np.array_equal(cls[site], labels) or len(np.unique(site)) != r:
        raise ValueError("Each pilot must represent exactly one packet energy")
    initial = np.bincount(cls, frame.y[:r]*m.count)
    left = initial.copy()
    c = 1.-np.mean(frame.model.amplitudes[:, 0]**2)
    var = np.bincount(cls, c*m.count**2)

    def noise(y, counts):
        if not update:
            return obs.noise_var
        return max(np.sqrt(2/N)*(y@y)/N, (y@y-energy@counts)/(N-r))

    class Measured(Projected):
        def __init__(self, s, y, h, refine=False, *, method):
            if int(s.k-h) != round(initial.sum()-left.sum()):
                raise ArithmeticError("Lost track of serial cancellations")
            step = copy(s)
            step.noise_var = noise(y, left)
            super().__init__(step, y, h, refine, method=method)

        def fit(self, power, groups):
            if len(groups) != len(left):
                raise ValueError("Expected contiguous energy classes")
            b = occupancy_model.offset(self.rank, m.pattern_energy, power)
            if np.isfinite(b):
                for j, block in enumerate(groups):
                    shift = tilt(self.rank[block]+b, left[j], var[j]*self.noise)
                    self.rank[block] += shift
                    self.pi[block] += shift
            # Reuse the calibrated intercept. Fitting it a second time would move every class again.
            with patch.object(occupancy_model, "offset", lambda *args: b):
                super().fit(power, groups)

        def identify(self, p):
            super().identify(p)
            left[labels[p]] -= 1.

    with patch.object(feedback, "Feedback", Measured):
        counts, info = first(obs, method="matched")
    left = initial.copy()
    for word, count in counts.items():
        left[labels[word >> m.b]] -= count
    v = noise(subtract(obs, counts), left)
    with patch.object(feedback, "Feedback", Projected):
        out, more = waveforms.extend(radio.Observation(m, obs.y, v, 0), counts, "cascade")
    calls = Counter(info["calls"])
    calls[512] += more["calls"]
    return out, dict(info, calls=dict(calls), reported=more["reported"], updated=float(v*c))
