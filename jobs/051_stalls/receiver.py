"""Blind stalled-frame experiments. The transmitter and earlier receivers are frozen."""
from pathlib import Path
import sys

import numpy as np

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
OUT = ROOT/"results/dec51_stalls"
sys.path.insert(0, str(JOB.parent/"050_robust_power"))
import power
from power import paired, radio, waveforms
from code_design import Tree, feedback

scl = paired.fast_scl


def paths(code, llr):
    """Retain the ordinary list before its CRC filter. Same order as the 046 kernel."""
    n, limit = code.n, code.list_size
    if n != 256 or not 1 <= limit <= 4096 or code.crc_bits != 16 or llr.shape != (n,) or not np.isfinite(llr).all():
        raise ValueError("Expected a CRC16 polar code of length 256")
    u, metric = np.empty((limit, n), np.uint8), np.empty(limit)
    size = scl._kernel()(np.ascontiguousarray(llr, dtype=float), np.ascontiguousarray(code.frozen, np.uint8),
                         n, limit, isinstance(code, scl.RepetitionPolarCode), u, metric)
    data = u[:size, code.information]
    checks = scl._syndromes(code.payload_bits, code.crc_bits)
    syndrome = np.bitwise_xor.reduce(data*checks, axis=1)
    return data, metric[:size], syndrome


def evidence(bank, p, llr, payload):
    """Log likelihood relative to a blank and a same-placement auxiliary polar word."""
    encoded = bank.model.code.encode(payload)
    raw = bank.positive-llr[encoded == 1].sum()
    alternative = bank.positive+feedback.log_average(llr)+bank.der.message(llr, evidence=True)[2]
    return raw, raw-alternative


def signed_run(obs, bank_type, forced, learned):
    from unittest.mock import patch
    from scipy.special import logsumexp
    from calibrate import WEIGHTS, features

    pending, withheld = None, 0
    ordering = np.zeros(5, dtype=int)

    class Signed(bank_type):
        def llr(self, p, discrete):
            nonlocal pending
            if pending is not None:
                raise RuntimeError("Missing signed list call")
            soft = super().llr(p, discrete)
            if hasattr(self, "order_counts"):
                ordering[:] += self.order_counts
            pending = self, p
            return soft

    def decode(code, llr):
        nonlocal pending, withheld
        if pending is None:
            return scl.decode_list(code, llr)
        bank, p = pending
        pending = None
        soft = llr.copy()
        if forced:
            soft[0] = 1024.
        if not learned:
            result = scl.decode_list(code, soft)
            if hasattr(bank, "raw"):
                llr[:] = bank.raw
            return result
        data, costs, syndrome = paths(code, soft)
        idx = np.flatnonzero(syndrome == 0)
        idx = idx[np.argsort(costs[idx], kind="stable")]
        payloads = data[idx, :code.payload_bits]
        if len(idx):
            raw, own = evidence(bank, p, llr, payloads[0])
            blank = raw-bank.model.B*np.log(2.)+np.log(bank.left)
            metric = costs[idx[0]]
            x = features(blank, own-bank.model.b*np.log(2.), (costs < metric).sum(), -metric-logsumexp(-costs), code.list_size)
            if blank >= 0. and x@WEIGHTS >= -np.log(4.):
                bank.positive = -np.inf
                withheld += 1
        return payloads, costs[idx]

    with patch.object(feedback, "Feedback", Signed), patch.object(scl.PolarCode, "decode_list", decode), \
            patch.object(scl.RepetitionPolarCode, "decode_list", decode):
        action, info = waveforms.run(obs, method="matched+cascade")
    if pending is not None:
        raise RuntimeError("Unconsumed signed query")
    if ordering[0]:
        info["order_counts"] = ordering.tolist()
    return action, dict(info, withheld=withheld)


def run(scenario, *, method="rescue"):
    from unittest.mock import patch
    from convolution import AllSigned
    from refine import AllBounded, Bounded, Compiled, Stronger
    if method in ("rescue", "budget", "ordered"):
        return reviewed(scenario, method)
    if method == "patch":
        from challenge import extend
        action, info = run(scenario, method="one")
        fixed, calls, meta = extend(scenario, action, info["calls"])
        return fixed, dict(info, calls=calls, correction=meta)
    if method in ("force", "learn", "condition", "single", "monotone", "stronger"):
        if method == "monotone":
            from ordered import Ordered
            bank = Ordered
        else:
            bank = {"condition": AllBounded, "single": Bounded, "stronger": Stronger}.get(method, AllSigned)
        action, info = signed_run(scenario, bank, method != "learn", method == "learn")
    elif method in ("one", "all", "fast", "compiled"):
        bank = {"one": feedback.Feedback, "all": AllSigned, "fast": Bounded, "compiled": Compiled}[method]
        with patch.object(feedback, "Feedback", bank):
            action, info = waveforms.run(scenario, method="matched+cascade")
    else:
        raise ValueError("Unknown receiver")
    native = info.pop("native", None)
    info.pop("fitted", None)
    if native is not None:
        info["native_length"] = native.total()
    return action, info


def reviewed(scenario, method):
    """Replace a suspicious word in place. Retry on the original samples only when energy remains high."""
    from collections import Counter
    from time import perf_counter
    from challenge import correct, subtract

    start = perf_counter()
    initial = {"rescue": "condition", "budget": "single", "ordered": "monotone"}[method]
    kept, meta = run(scenario, method=initial)
    base = perf_counter()-start
    # The existing low-activity decision and its false-alarm bound apply unchanged.
    if not paired.sparse.route(scenario):
        return kept, meta
    checked, review = correct(scenario, kept)
    y = subtract(scenario, checked)
    excess = float(y@y-scenario.noise_var*len(y))
    count = Counter(meta["calls"])
    count[128] += review["calls"]
    audit = dict(review, excess=excess, retry=False, changed=False, base=base, before_calls=meta["calls"],
                 before_report=meta["reported"], first=perf_counter()-start)
    if "order_counts" in meta:
        audit["order_counts"] = meta["order_counts"]
    if excess > 80.:
        alternative, other = run(scenario, method="fast")
        z = subtract(scenario, alternative)
        count.update(other["calls"])
        audit.update(retry=True, changed=bool(z@z < y@y), other_calls=other["calls"],
                     other_excess=float(z@z-scenario.noise_var*len(z)))
        if audit["changed"]:
            audit["replaced"] = sorted(checked.items())
            checked, meta = alternative, other
    return checked, dict(meta, calls=dict(count), review=audit)
