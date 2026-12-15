"""Cold-start B100. A blind receiver can read only the public encoder and one real observation."""
from collections import Counter
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import stdtrit

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB.parent/"051_stalls"))
import receiver
from receiver import feedback, power, radio, scl, waveforms
from light import certificate

OUT = receiver.OUT.parent/"dec52_blind_noise"
N, M = radio.N, radio.M


@dataclass(frozen=True, slots=True)
class Frame:
    model: object
    y: np.ndarray


def geometry(seed, profile="new", design="plain"):
    relaxed = profile in ("paper300", "split2", "split4", "slope", "capped")
    if design == "quiet":
        from baselines.odma_polar import ODMAPolarBaseline
        if profile != "new":
            raise ValueError("Quiet control uses the 049 packet energies")
        r = 512
        block = ODMAPolarBaseline(100, N-r, seed, prefix_bits=15, code_length=M, crc_bits=16, list_size=128)
        m = waveforms.make(block.polar, block.positions, power.powers(profile))
        waveforms.check(m)
        m.quiet = r
        return m
    if relaxed:
        from peaks import levels
        m = power.coded(seed, 15, 16, levels(profile, power.powers("new")))
        if m.B != 100 or m.n != N or len(m.groups) != M or m.keys[0] != 0:
            raise ValueError("Invalid code for peak study")
    else:
        m = power.geometry(seed, profile)
        waveforms.check(m)
    if design == "plain":
        return m
    return measured(m,seed,design,relaxed)


def measured(m, seed, design, relaxed):
    if design not in ("meter", "hot", "classes", "spread", "equal", "balanced"):
        raise ValueError(design)
    # Only the first sign is +1 on every polar word.
    if np.any(m.positions[:, 1:] == 0):
        raise ValueError("Expected sorted positions")
    e = m.pattern_energy
    if design in ("meter", "hot"):
        # Solve a = b(e-a²) without subtraction. Saturate the largest allowed pilot.
        b = np.sqrt(M/e.max())/(M-1) if design == "meter" else .15/(e.max()-.15**2)
        a = 2*b*e/(1+np.sqrt(1+4*b*b*e))
        m.positions[:, 0] = 0
        m.meter = np.array([1/b])
        m.count = np.array([1/a.mean()])
    else:
        levels, group = np.unique(e, return_inverse=True)
        copies = np.full(len(levels), 4 if design == "spread" else 1)
        if design == "balanced":
            copies = np.maximum(1,np.rint(9*np.bincount(group)/m.p).astype(int))
        start = np.cumsum(copies)-copies
        m.positions[:, 0] = start[group]+np.arange(m.p)%copies[group]
        ap = np.sqrt(levels/M)
        if design == "equal":
            ap[:] = ap.max()
        a = ap[group]
        ap = np.repeat(ap, copies)
        m.meter = (np.repeat(levels, copies)-ap*ap)/ap
        m.count = 1/ap
        # Relocate only variable chips that would land in a measurement slot.
        r = len(ap)
        rng = np.random.default_rng([52100, seed])
        for p in np.flatnonzero(m.positions[:, 1] < r):
            at = m.positions[p, 1:]
            for j in np.flatnonzero(at < r):
                while (site := rng.integers(r, N)) in at:
                    pass
                at[j] = site
    m.amplitudes[:, 0] = a
    m.amplitudes[:, 1:] = np.sqrt((e-a*a)/(M-1))[:, None]
    m.mean[:] = np.bincount(m.positions[:, 0], a, minlength=N)/m.p
    if not np.allclose(np.square(m.amplitudes).sum(1), e, rtol=0., atol=1.e-13):
        raise ArithmeticError("Invalid transmitted energy")
    if not relaxed and design != "hot":
        waveforms.check(m)
    return m


def meter(frame):
    m, y = frame.model, frame.y
    data = copy(m)
    c = 1.-np.mean(m.amplitudes[:, 0]**2)
    if hasattr(m,"mass"):
        c = 1.-m.mass@(m.amplitudes[:,0]**2)
    data.amplitudes = m.amplitudes/np.sqrt(c)
    data.amplitudes[:, 0] = 0.
    data.mean = np.zeros(N)
    data.pattern_energy = np.einsum("ij,ij->i", data.amplitudes, data.amplitudes)
    z = y/np.sqrt(c)
    r = len(m.meter)
    z[:r] = 0.
    total = y[:r]@m.meter
    v = (y[r:]@y[r:]-total)/(N-r)
    return data, z, v, c, float(y[:r]@m.count)


def moments(frame):
    m, y = frame.model, frame.y
    q = m.mean@m.mean
    s = y@y
    projection = (m.mean@y)/q
    # Leading fourth cumulant for uniform sites. Use the coherent projection in crowded frames.
    gamma = np.mean(m.pattern_energy**2)/M-3/N
    fourth = (np.sum(y**4)-3*s*s/(N+2))/gamma
    ratio = (24.*N*(s/N)**4/gamma**2)/(s/(N*q))
    k = float(np.clip((fourth+ratio*projection)/(1+ratio), 0., radio.MAX_K))
    return m, y, (s-k-q*k*(k-1))/N, 1., k


def track(obs):
    """Receiver-only experiment. Re-estimate uncertainty as the remaining interference thins."""
    from residual import subtract
    from code_design import run as first
    m = obs.model
    scale = float(obs.y@obs.y)/N
    slack = min(48, max(6, int(np.ceil(1.5*np.sqrt(scale/(m.mean@m.mean))))))

    class Adaptive(feedback.Feedback):
        def __init__(self, s, y, h, refine=False, *, method):
            stage = copy(s)
            if y is not s.y and not np.array_equal(y, s.y):
                stage.noise_var = residual_noise(y)
            super().__init__(stage, y, h, refine, method=method)

    def residual_noise(y):
        current = float(y@y)/N
        # Shift from the opening estimate to the residual moments as interference clears.
        weight = min(1., (current/scale)**2)
        update = moments(Frame(m, y))[2]
        return np.clip(weight*obs.noise_var+(1-weight)*update, np.sqrt(2/N)*current, current)

    with patch.object(feedback, "Feedback", Adaptive):
        counts, meta = first(obs, method="matched", slack=slack)
    rem = subtract(obs, counts)
    v = residual_noise(rem)
    revised = radio.Observation(m, obs.y, v, 0)
    out, info = waveforms.extend(revised, counts, "cascade")
    calls = Counter(meta["calls"])
    calls[512] += info["calls"]
    return out, dict(meta, calls=dict(calls), reported=info["reported"], updated=float(v))


class Projected(feedback.Feedback):
    """Use the lookup tables for the 255 equal chips. The isolated measurement has zero data likelihood."""
    def __init__(self, s, y, h, refine=False, *, method):
        self.data = m = s.model
        if not hasattr(m, "meter") or np.any(m.amplitudes[:, 0]) or np.any(m.amplitudes[:, 1:] != m.amplitudes[:, 1:2]):
            raise ValueError("Expected one removed measurement per packet")
        lookup = copy(s)
        lookup.model = self.flat_model = copy(m)
        lookup.model.amplitudes = np.broadcast_to(m.amplitudes[:, 1:2], m.amplitudes.shape)
        super().__init__(lookup, y, h, refine, method=method)

    def scores(self, block, terms):
        terms[:, 0] = 0.
        super().scores(block, terms)

    def fit(self, power, groups):
        self.model = self.flat_model
        super().fit(power, groups)
        self.model = self.data
        r = len(self.model.meter)
        self.mean[:r], self.var[:r] = 0., self.noise


def projected(obs, method):
    if method == "one":
        return receiver.run(obs, method=method)
    if method == "table":
        with patch.object(feedback, "Feedback", Projected):
            return waveforms.run(obs, method="matched+cascade")
    if method in ("single", "budget"):
        # 051 uses a flat 256-chip approximation in the refinement. Use the full 255-chip calculation.
        import refine
        with patch.object(refine, "Bounded", Projected), patch.object(feedback, "Feedback", Projected):
            return receiver.run(obs, method=method)
    raise ValueError(method)


def safe(obs, frame, c, raw):
    """Two scale-free checks on the fitted output. Never impose a required output length."""
    from challenge import correct, subtract
    m = frame.model
    r = len(m.count)
    if r < 2 or not np.allclose(m.count[m.positions[:,0]]*m.amplitudes[:,0], 1., rtol=0., atol=1.e-12):
        raise ValueError("The calibrated count test requires a unit count response to every packet")
    d = N-r
    first, info = projected(obs,"single")
    rem = subtract(obs,first)
    # sqrt(d-1) is below the mean Gaussian radius used in the convexity proof.
    floor = (rem@rem)/(d-1)
    checked, review = correct(radio.Observation(obs.model, obs.y, max(obs.noise_var, floor), 0), first)
    calls = Counter(info["calls"])
    calls[128] += review["calls"]
    y = subtract(obs,checked)
    sd = np.sqrt((m.count@m.count)*c*(y@y)/d)
    statistic = float((raw-checked.total())/sd)
    retry = statistic > stdtrit(d,.999)
    out = checked
    if retry:
        alternative, other = projected(obs,"table")
        calls.update(other["calls"])
        # Profile the Gaussian scale using all physical samples, including the measurements.
        a,b = subtract(frame,alternative), subtract(frame,checked)
        if a@a < b@b:
            out = alternative
    return out, dict(info, calls=dict(calls), reported=info["estimate"], statistic=statistic, retry=bool(retry),
                     changed=out != checked, swaps=len(review["swaps"]))


def run(scenario, *, method="one"):
    if type(scenario) is not Frame:
        raise TypeError("Use Frame(model, y). No calibrated metadata.")
    m, y = scenario.model, scenario.y
    if y.shape != (N,) or not np.isfinite(y).all():
        raise ValueError("Expected one finite real frame")
    if hasattr(m, "quiet"):
        v = float(y[-m.quiet:]@y[-m.quiet:])/m.quiet
        data, z, c = m, y, 1.
        raw = radio.estimate(radio.Observation(m,y,v,0))[0]
    else:
        data, z, v, c, raw = meter(scenario) if hasattr(m, "meter") else moments(scenario)
    # Cross terms can make an unbiased subtraction negative. Resolve only down to one
    # Gaussian energy standard deviation of the observation and log active constraints.
    floor = np.sqrt(2/N)*float(z@z)*c/N
    if not floor > 0.:
        raise ArithmeticError("Degenerate observation")
    clipped = bool(v < floor)
    return decode(scenario, method, data, z, max(v, floor), c, raw, clipped)


def calibrated(frame, v, method):
    """Reference arm only. Same projected observation and raw estimate, but supplied variance."""
    data, z, _, c, raw = meter(frame)
    return decode(frame, method, data, z, v, c, raw, False)


def decode(frame, method, data, z, v, c, raw, clipped):
    m, y = frame.model, frame.y
    obs = radio.Observation(data, z, v/c, 0)
    if method == "track":
        if hasattr(m, "meter"):
            raise ValueError("Tracking uses the natural polar mean")
        action, meta = track(obs)
    elif hasattr(m, "meter"):
        # The opening budget can use the class counts. Residual fits still need energy estimates.
        original = radio.estimate
        with patch.object(radio, "estimate", lambda x: (raw, None) if x is obs else original(x)):
            if method == "safe":
                action, meta = safe(obs,frame,c,raw)
            elif method in ("tilt", "update"):
                from conditional import run as conditional
                action, meta = conditional(obs, frame, method == "update")
            else:
                action, meta = projected(obs, method)
    else:
        action, meta = receiver.run(obs, method=method)
    ok = certificate(m, y, action)
    if method == "safe":
        from residual import subtract
        tail = subtract(obs,action)
        meta["updated"] = float(c*(tail@tail)/(N-len(m.count)))
    return (action if ok else Counter()), dict(meta, vhat=float(v), initial=float(raw), veto=not ok, clipped=clipped)
