"""B100 Job 045 and in-frame count measurements. No active count or frame seed in the receiver input."""
from collections import Counter
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'jobs/044_polar_matched')]
import physical
import transfer
from baselines.polar import PolarCode
from framework.polar_tractable import PolarScenario, integer

P, N, M = 16384, 30000, 256
GROUP = 3*np.arange(P)//P
LEVELS = np.array(physical.POWER_LEVELS)
LEVELS /= LEVELS[GROUP].mean()
MAX_K = 320
IDLE_LIMIT = chi2.isf(.005, N)


@dataclass(frozen=True)
class Observation:
    model: object
    y: np.ndarray
    noise_var: float
    slots: int


def geometry(seed, slots):
    if slots == 0:
        return physical.geometry(seed)
    if slots not in (1, 3):
        raise ValueError("Expected zero, one or three count measurements")
    # Both pilot designs use identical 255-position data banks and leave three resources clear of data.
    rng = np.random.default_rng(seed)
    pos = np.empty((P, M), dtype=int)
    pos[:, 0] = GROUP if slots == 3 else 0
    for row in pos:
        row[1:] = 3 + np.sort(rng.choice(N-3, M-1, replace=False))
    energy = LEVELS[GROUP]
    pilot = energy/M if slots == 3 else np.full(P, energy.max()/M)
    amp = np.empty_like(pos, dtype=float)
    amp[:, 0] = np.sqrt(pilot)
    amp[:, 1:] = np.sqrt((energy-pilot)/(M-1))[:, None]
    model = transfer.make_model(PolarCode(86, M, 16, 128), pos, amp, N)
    if len(model.groups) != M or model.groups[0].tolist() != [0]:
        raise ValueError("Count signal requires a unique constant first sign")
    return model


def transmit(model, slots, seed, k, db):
    if not 0 <= k <= MAX_K:
        raise ValueError("Load outside declared range")
    rng = np.random.default_rng([46101, seed])
    bits = rng.integers(2, size=(k, 100), dtype=np.uint8)
    labels = [integer(row) for row in bits]
    var = 1/(200*10**(db/10))
    y = np.random.default_rng([46102, seed]).standard_normal(N)*np.sqrt(var)
    for word in labels:
        p, x = model.symbols(word)
        y[model.positions[p]] += x
    return Observation(model, y, var, slots), labels


def estimate(obs):
    if obs.slots:
        a = obs.model.amplitudes[:, 0]
        amps = a[:1] if obs.slots == 1 else a[np.r_[0, np.flatnonzero(np.diff(GROUP)) + 1]]
        counts = obs.y[:obs.slots]/amps
        return float(counts.sum()), counts
    q = obs.model.mean @ obs.model.mean
    raw = max(0., obs.y @ obs.y - N*obs.noise_var)
    return float(2*raw/(1-q + np.sqrt((1-q)**2 + 4*q*raw))), None


def project(obs, budget):
    if not obs.slots:
        return PolarScenario(obs.model, obs.y, budget, obs.noise_var)
    # The count observation has already been used. Remove it from all residuals, and rescale data and noise together.
    model = copy(obs.model)
    mean_data = 1. - np.mean(model.amplitudes[:, 0]**2)
    model.amplitudes = model.amplitudes/np.sqrt(mean_data)
    model.amplitudes[:, 0] = 0.
    model.pattern_energy = np.einsum("ij,ij->i", model.amplitudes, model.amplitudes)
    model.mean = np.zeros(N)
    y = obs.y/np.sqrt(mean_data)
    y[:3] = 0.
    return PolarScenario(model, y, budget, obs.noise_var/mean_data)


def decode(obs, budget, class_counts=None):
    s = project(obs, budget)
    provider = transfer.native
    if class_counts is not None:
        from class_receiver import native
        provider = lambda scenario: native(scenario, class_counts)
    # One receiver at a time per worker. The provider override is local to this call.
    with patch.object(transfer, "native", provider):
        action, meta = transfer.run(s)
    if not meta["complete"]:
        raise RuntimeError("Incomplete count fit")
    first = meta["native"]
    calls = {128: first["calls"] + meta["continuation"]["actual_scl_calls"],
             512: sum(len(b["patterns"]) for b in meta["rollback_batches"]),
             4096: len(meta["terminal_queries"]) + int(meta["rate_challenge"]["issued"])}
    return Counter(action), dict(budget=budget, native=Counter(meta["native_accepted"]), rounds=first["rounds"],
                                 fitted=Counter(dict(meta["cancellation_action"])), calls=calls)


def allocate(counts, total):
    # Least-squares nonnegative integer totals with the same overall estimate as the scalar control.
    out = np.zeros(3, dtype=int)
    for _ in range(total):
        out[np.argmax(counts - out)] += 1
    return out


def run(scenario, *, use_classes=False, slack=0, fitted=False):
    obs = scenario
    raw, counts = estimate(obs)
    khat = int(np.clip(np.rint(raw), 0, MAX_K))
    if obs.y @ obs.y <= IDLE_LIMIT*obs.noise_var:
        return Counter(), dict(estimate=0, raw=raw, idle=True, budget=0, calls={})
    if use_classes and obs.slots != 3:
        raise ValueError("Class tracking needs three count measurements")
    budget = max(1, min(MAX_K, khat+slack))
    classes = allocate(counts, budget) if use_classes else None
    result, meta = decode(obs, budget, classes)
    return meta["fitted"] if fitted else result, dict(meta, estimate=khat, raw=raw, idle=False)


def score(labels, action):
    if any(type(w) is not int or not 0 <= w < 1<<100 or type(c) is not int or c < 1 for w, c in action.items()):
        raise ValueError("Expected integer counts for legal full messages")
    truth, out = Counter(labels), Counter(action)
    missed = truth - out
    by_class = [0, 0, 0]
    for w, copies in missed.items():
        by_class[GROUP[w >> 86]] += copies
    return dict(miss=missed.total(), false=(out-truth).total(), length=out.total(), by_class=by_class,
                membership=sum(c for w, c in truth.items() if w not in out))
