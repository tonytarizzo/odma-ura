"""Matched sign feedback for alternate polar rates. See test_code_design.py for independent sums."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"048_interference"))
from paired import radio, sparse
import feedback
import reference
from baselines.odma_polar import ODMAPolarBaseline
from baselines import polar


def split_order(left, k):
    """Keep the best synthetic channels within each half. Apply to every downstream list width."""
    if not 16 <= left <= 26 or k < left or k-left > 128:
        raise ValueError("Unsupported derivative rank")
    r = polar._RELIABILITY
    first, second = r[r < 128], r[(r >= 128) & (r < 256)]
    return np.r_[first[:-left], second[:left-k], first[-left:], second[left-k:]]


def split_geometry(seed, left, energy):
    order = split_order(left, 102)
    with patch.object(polar, "_RELIABILITY", order):
        model = geometry(seed, energy=energy)
    model.code.split_order = order
    return model


def split_run(scenario, method):
    # DEC-38 rebuilds the code at every list width. Each must carry the same information set.
    with patch.object(polar, "_RELIABILITY", scenario.model.code.split_order):
        return run(scenario, method=method)


def geometry(seed, prefix=14, crc=16, energy=None):
    if prefix not in (12, 13, 14, 15, 16) or crc not in (8, 12, 16):
        raise ValueError("Unsupported prefix or CRC profile")
    block = ODMAPolarBaseline(100, radio.N, seed, prefix_bits=prefix, code_length=256, crc_bits=crc, list_size=128)
    group = 3*np.arange(block.num_patterns)//block.num_patterns
    level = radio.LEVELS.copy()
    if prefix != 14:
        counts = np.bincount(group)
        level[1] = (block.num_patterns-counts[0]*level[0]-counts[2]*level[2])/counts[1]
    if energy is None:
        energy = level[group]
    amp = np.broadcast_to(np.sqrt(energy[:, None]/256), block.positions.shape)
    return radio.transfer.make_model(block.polar, block.positions, amp, radio.N)


def partition(code):
    """Monomials global, independent per bit 0, and independent per (bit 0, bit 1)."""
    masks = {127-int(i) for i in code.information if i < 128}
    shared = sorted(x for x in masks if not x & 1 and x | 1 not in masks)
    half = sorted(x for x in masks if not x & 3 and x | 1 in masks and x | 3 not in masks)
    local = sorted(x for x in masks if not x & 3 and x | 3 in masks)
    expanded = set(shared) | {m | b for m in half for b in range(2)} | {m | b for m in local for b in range(4)}
    rank = len(shared)+2*len(half)+4*len(local)
    if expanded != masks or rank != len(masks) or rank > code.payload_bits or code.n != 256:
        raise ValueError("Expected a nested polar monomial set with all left channels carrying payload")
    return shared, half, local


def binary(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


class Tree:
    """Exact contraction of the pair-sign prior. Free first-half variable signs as in Job 048."""
    def __init__(self, code):
        shared, half, local = partition(code)
        self.rank = len(shared)+2*len(half)+4*len(local)
        # A global coefficient with bit 1 and a half coefficient may act on the same monomial in a quarter.
        terms = sorted({x & ~3 for x in shared+half})
        if set(local) & set(terms):
            raise ValueError("Quarter offsets must be distinct from the external terms")

        def xor_keys(basis, b):
            weight = np.array([1 << terms.index(x & ~3) if b or not x & 2 else 0 for x in basis])
            return np.bitwise_xor.reduce(binary(len(basis))*weight, axis=1)

        y = xor_keys(half, 0)
        self.index = np.stack([xor_keys(shared, b)[:, None] ^ y[None, :] for b in (0, 1)])
        idx = 4*np.arange(32)
        masks = np.array(local+terms)[:, None]
        values = ((idx & masks) == masks).astype(np.uint8)
        self.sign = 1.-2.*((binary(len(masks)) @ values) & 1)
        self.pos, self.neg = (1+self.sign)/2, (1-self.sign)/2
        self.shape = (2, 2, 1 << len(terms), 1 << len(local))

    def infer(self, g):
        """Root is shared, then two independent halves and four conditionally independent quarters."""
        fields = (g.reshape(32, 2, 2).T @ self.sign.T).reshape(self.shape)
        peak = fields.max(axis=(2, 3), keepdims=True)
        w = np.exp(fields-peak)
        v = w.sum(3)[:, np.arange(2)[:, None, None], self.index]
        left, right = (v[:, 0]*v[:, 1]).sum(2)
        other = v[:, ::-1]*np.stack((right, left))[:, None, :, None]
        msg = np.stack([np.bincount(self.index[b].ravel(), other[h, b].ravel(), minlength=w.shape[2])
                        for h in (0, 1) for b in (0, 1)]).reshape(w.shape[:-1])
        mass = (w*msg[..., None]).reshape(2, 2, -1)
        a, b = mass @ self.pos, mass @ self.neg
        if min(a.min(), b.min()) > 1e-260:
            return .5*(np.log(a)-np.log(b)).T.ravel(), np.log(left @ right)+peak.sum()
        return self.log_infer(fields)

    def log_infer(self, fields):
        """Retain unlikely sign mass at high SNR."""
        v = logsumexp(fields, axis=3)[:, np.arange(2)[:, None, None], self.index]
        left, right = logsumexp(v[:, 0]+v[:, 1], axis=2)
        other = v[:, ::-1]+np.stack((right, left))[:, None, :, None]
        msg = np.full(fields.shape[:-1], -np.inf)
        for h, b in np.ndindex(2, 2):
            np.logaddexp.at(msg[h, b], self.index[b], other[h, b])
        mass = (fields+msg[..., None]).reshape(2, 2, -1, 1)
        plus = logsumexp(mass, b=self.pos, axis=2)
        minus = logsumexp(mass, b=self.neg, axis=2)
        return .5*(plus-minus).T.ravel(), logsumexp(left+right)

    def message(self, llr, evidence=False):
        x, y = llr.reshape(2, 128)/2
        g = (np.logaddexp(x+y, -x-y)-np.logaddexp(x-y, -x+y))/2
        g[0] = y[0]
        post, z = self.infer(g)
        t = np.tanh(llr.reshape(2, 128)/2)
        t[0, 0] = 1.
        mean = (np.tanh(post-g)*t[::-1]).ravel()
        mean[0] = 1.
        if not evidence:
            return mean

        def logcosh(x):
            return np.logaddexp(x, -x)-np.log(2.)

        logz = z-self.rank*np.log(2.)-logcosh(g).sum()
        omitted = np.tile(logz+logcosh(post-g)+logcosh(g)-logcosh(post), 2)
        omitted[0] = logz
        return mean, omitted, logz


def run(scenario, *, method="joint", slack=6):
    if not sparse.route(scenario):
        threshold = chi2.isf(sparse.ALPHA/scenario.model.p, scenario.model.code.n)
        with patch.object(reference, "SCAN45", threshold):
            return reference.scan45(scenario)
    if method == "dec":
        return radio.run(scenario, fitted=True, slack=slack)
    if method in ("joint", "joint_sign"):
        return feedback.run(scenario, method=method, slack=slack)
    if method not in ("matched", "matched_sign"):
        raise ValueError("Unknown code-design receiver")
    law = Tree(scenario.model.code)
    with patch.object(feedback, "Derivative", lambda maximum: law):
        return feedback.run(scenario, method="joint" if method == "matched" else "joint_sign", slack=slack)
