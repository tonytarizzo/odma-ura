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


def reduce_column(column, basis):
    while column and (k := column.bit_length()) in basis:
        column ^= basis[k]
    return column


def independent_first(columns, order):
    basis, chosen = {}, []
    for i in order:
        v = reduce_column(columns[i], basis)
        if v:
            basis[v.bit_length()] = v
            chosen.append(i)
    return chosen+[j for j in order if j not in chosen]


def rank_order(code, name):
    if (code.payload_bits, code.n, code.crc_bits) != (85, 256, 16):
        raise ValueError("Expected the 15-bit CRC16 transmitter")
    x = code.encode(np.eye(85, dtype=np.uint8))
    columns = [int.from_bytes(np.packbits(row, bitorder="little"), "little") for row in x.T]
    left = [a ^ b for a,b in zip(columns[:128], columns[128:])]
    if columns[0] or max(left).bit_length() != 22:
        raise ValueError("Unexpected polar projection")
    if name == "individual":
        seq = [128]+[j for i in range(1,128) for j in (i, i+128)]
        return np.argsort(independent_first(columns, seq)+[0])
    a, b, chosen = {}, {}, [0]
    a[left[0].bit_length()] = left[0]
    for i in range(1, 128):
        u = reduce_column(left[i], a)
        v = reduce_column(columns[i] >> 22, b)
        if not v or (len(a) < 22 and not u):
            continue
        if u:
            a[u.bit_length()] = u
        b[v.bit_length()] = v
        chosen.append(i)
    if (len(a), len(b)) != (22, 63):
        raise ArithmeticError("Joint bases unavailable")
    pairs = chosen+[i for i in range(1, 128) if i not in chosen]
    seq = [128]+[j for i in pairs[1:] for j in (i, i+128)]
    return np.argsort(seq+[0])


def layout(m, name):
    if name not in ("adjacent", "opposite", "paired", "individual"):
        raise ValueError("Unknown pairing rule")
    if m.code.n != 256 or np.any(m.amplitudes != m.amplitudes[:, :1]):
        raise ValueError("Expected flat length-256 packets")
    energy = np.bincount(m.positions.ravel(), weights=np.repeat(m.pattern_energy, m.code.n), minlength=m.n)
    sites = np.empty_like(m.positions)
    rank = rank_order(m.code, name) if name in ("paired", "individual") else None
    for start in range(0, len(sites), 1024):
        rows = m.positions[start:start+1024]
        cost = energy[rows]
        order = pair_order(cost, name == "adjacent") if rank is None else np.argsort(cost, axis=-1, kind="stable")[:, rank]
        sites[start:start+1024] = np.take_along_axis(rows, order, axis=1)
    return radio.transfer.make_model(m.code, sites, m.amplitudes, m.n)


def geometry(seed, name):
    if name in ("isolated", "mixed"):
        from pools import bank
        return bank(seed, name)
    if name in ("adjacent", "opposite", "paired", "individual"):
        return layout(power.geometry(seed, "unaware"), name)
    return power.geometry(seed, name)
