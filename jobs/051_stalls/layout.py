"""Pair soft channels on the public dictionary. No load or measured noise enters the interleaver."""
import numpy as np

from receiver import power, radio


def pair_order(cost, best):
    """Return [constant, first members..., mate of constant, second members...]."""
    order = np.argsort(cost, axis=-1, kind="stable")
    if best:
        idx = np.r_[-1, np.arange(1, order.shape[-1]-1, 2), 0, np.arange(2, order.shape[-1], 2)]
    else:
        mid = order.shape[-1]//2
        idx = np.r_[0, np.arange(1, mid), -1, np.arange(order.shape[-1]-2, mid-1, -1)]
    return order[..., idx]


def layout(m, name):
    if name not in ("adjacent", "opposite"):
        raise ValueError("Unknown pairing rule")
    if m.code.n != 256 or np.any(m.amplitudes != m.amplitudes[:, :1]):
        raise ValueError("Expected flat length-256 packets")
    energy = np.bincount(m.positions.ravel(), weights=np.repeat(m.pattern_energy, m.code.n), minlength=m.n)
    sites = np.empty_like(m.positions)
    for start in range(0, len(sites), 1024):
        rows = m.positions[start:start+1024]
        order = pair_order(energy[rows], name == "adjacent")
        sites[start:start+1024] = np.take_along_axis(rows, order, axis=1)
    return radio.transfer.make_model(m.code, sites, m.amplitudes, m.n)


def geometry(seed, name):
    if name in ("adjacent", "opposite"):
        return layout(power.geometry(seed, "unaware"), name)
    return power.geometry(seed, name)
