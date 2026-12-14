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

    class Signed(bank_type):
        def llr(self, p, discrete):
            nonlocal pending
            if pending is not None:
                raise RuntimeError("Missing signed list call")
            soft = super().llr(p, discrete)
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
            return scl.decode_list(code, soft)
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
    return action, dict(info, withheld=withheld)


def run(scenario, *, method):
    from unittest.mock import patch
    from convolution import AllSigned
    if method in ("force", "learn"):
        action, info = signed_run(scenario, AllSigned, method == "force", method == "learn")
    elif method in ("one", "all"):
        bank = AllSigned if method == "all" else feedback.Feedback
        with patch.object(feedback, "Feedback", bank):
            action, info = waveforms.run(scenario, method="matched+cascade")
    else:
        raise ValueError("Unknown receiver")
    native = info.pop("native", None)
    info.pop("fitted", None)
    if native is not None:
        info["native_length"] = native.total()
    return action, info
