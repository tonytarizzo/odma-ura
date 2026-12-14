"""Fixed B100 profiles. Each public bank is chosen independently of the load."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB.parent/"048_interference"))
import paired
from paired import radio
from radio import N, M, P, GROUP, LEVELS, PolarCode, transfer

PEAK = LEVELS[-1]
OUT = paired.OUT.parent/"dec49_joint_design"


def three(weak, peak=PEAK, sizes=None):
    index = GROUP if sizes is None else np.searchsorted(np.cumsum(sizes)[:-1], np.arange(P), side="right")
    count = np.bincount(index)
    mid = (P-weak*count[0]-peak*count[2])/count[1]
    return np.array([weak, mid, peak])[index]


def powers(profile):
    if profile == "base":
        return LEVELS[GROUP]
    if profile == "lift":
        return three(.70)
    if profile == "stair":
        return three(.70, 1.34)
    if profile == "few":
        return three(.68, sizes=[6144, 6144, 4096])
    if profile == "many":
        return three(.62, sizes=[6144, 4096, 6144])
    if profile == "two":
        return np.repeat([.78, 1.22], P//2)
    if profile == "ramp":
        levels = np.geomspace(1., 1.94, 8)
        return np.repeat(levels/levels.mean(), P//8)
    if profile == "tilt":
        return three(.72, 1.36, [6144, 5120, 5120])
    if profile == "tight":
        return three(.72, 1.30)
    if profile == "flow":
        return three(.70, 1.32, [7168, 3072, 6144])
    if profile == "bridge":
        return three(.69, 1.38)
    if profile == "softpeak":
        return three(LEVELS[0], 1.38)
    if profile == "restore":
        return three(.69)
    if profile == "balance":
        return three(.69, sizes=[6144, 5120, 5120])
    if profile == "middle":
        return three(.67, 1.38)
    raise ValueError(profile)


def make(code, positions, energy, layout=""):
    if layout in ("hot", "cold"):
        # Seven accelerated chips. The two assignments have exactly the same energy histogram.
        high = PEAK/M
        a = np.broadcast_to(np.sqrt((energy[:, None]-7*high)/(M-7)), positions.shape).copy()
        a[:, np.arange(32, M, 32) if layout == "hot" else np.arange(1, 14, 2)] = np.sqrt(high)
    else:
        a = np.broadcast_to(np.sqrt(energy[:, None]/M), positions.shape)
    return transfer.make_model(code, positions, a, N)


def geometry(seed, profile):
    if profile == "base":
        return radio.geometry(seed, 0)
    if profile == "pilot":
        return radio.geometry(seed, 3)
    if profile.startswith("split"):
        from code_design import split_geometry
        left, name = profile[5:].split("-")
        return split_geometry(seed, int(left), powers(name))
    if profile.startswith("code"):
        from code_design import geometry as encoded
        parts, _, name = profile[4:].partition("-")
        prefix, crc = map(int, parts.split("_"))
        # Preserve each original energy class as a union of the longer prefixes.
        energy = np.repeat(powers(name), 1 << (prefix-14)) if name else None
        return encoded(seed, prefix, crc, energy)
    rng = np.random.default_rng(seed)
    name, _, layout = profile.partition("-")
    energy = powers(name)
    if layout == "slots":
        import placement
        pos = placement.positions(seed, "independent")
    else:
        pos = np.stack([np.sort(rng.choice(N, M, replace=False)) for _ in range(P)])
        if layout in ("shuffle", "all"):
            cols = pos[:, int(layout == "shuffle"):]
            rng.permuted(cols, axis=1, out=cols)
        elif layout not in ("", "hot", "cold"):
            raise ValueError(layout)
    return make(PolarCode(86, M, 16, 128), pos, energy, layout)


def check(model):
    if model.B != 100 or model.n != N or not np.isclose(model.pattern_energy.mean(), 1., rtol=0., atol=5e-14):
        raise ValueError("Physical profile outside the service contract")
    if model.pattern_energy.max() > PEAK+1e-12 or np.max(model.amplitudes)**2 > PEAK/M+1e-14:
        raise ValueError("Peak budget exceeded")
    if len(model.groups) != M or model.groups[0].tolist() != [0]:
        raise ValueError("Expected one fixed first sign and distinct variable signs")


def extend(scenario, counts, stage):
    from residual import revise
    if scenario.slots or hasattr(scenario.model.code, "split_order"):
        raise ValueError("Residual checks expect pilot-free standard polar codes")
    if stage not in ("retry", "review", "wide", "cascade"):
        raise ValueError("Unknown rescue variant")
    if not paired.sparse.route(scenario):
        return counts, dict(calls=0, reported=counts.total())
    return revise(scenario, counts, release=stage in ("review", "cascade"), rounds=15 if stage in ("wide", "cascade") else 3)


def run(scenario, *, method="joint"):
    if "+" in method:
        first, stage = method.split("+")
        counts, meta = run(scenario, method=first)
        out, extra = extend(scenario, counts, stage)
        calls = Counter(meta["calls"])
        calls[512] += extra["calls"]
        return out, dict(meta, calls=dict(calls), rescue=extra, reported=extra["reported"])
    if hasattr(scenario.model.code, "split_order"):
        from code_design import split_run
        return split_run(scenario, method)
    if scenario.slots and not paired.sparse.route(scenario):
        return paired.sparse.run(scenario)
    if method in ("screen", "screen_sign", "screen12", "screen24"):
        from screen import run as screened
        return screened(scenario, odds=method != "screen_sign", slack={"screen12": 12, "screen24": 24}.get(method, 6))
    if method in ("matched", "matched_sign", "dec", "dec6", "dec12", "dec24"):
        from code_design import run as coded
        if method.startswith("dec") and method != "dec":
            return coded(scenario, method="dec", slack=int(method[3:]))
        return coded(scenario, method=method)
    return paired.receiver(scenario, method)
