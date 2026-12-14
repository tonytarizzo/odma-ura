"""Maximum posterior mass left list under independent incoming evidence and a relaxed right child."""
import ctypes
from functools import lru_cache

import numpy as np

from receiver import Tree, radio, scl
from baselines.polar import polar_transform
import convolution


@lru_cache(maxsize=1)
def library():
    convolution.kernel()
    lib = ctypes.CDLL(str(convolution.BINARY))
    bits = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.top_left.argtypes = [real, index, bits, ctypes.c_int, bits, real]
    lib.top_left.restype = None
    lib.right_list.argtypes = [real, bits, ctypes.c_int, ctypes.c_int, real, index, bits]
    lib.right_list.restype = ctypes.c_int
    return lib


class Left:
    def __init__(self, code):
        self.tree = Tree(code)
        if self.tree.shape != (2, 2, 128, 4) or self.tree.index.shape != (2, 64, 16) or self.tree.rank != 22:
            raise ValueError("Expected the rank-22 left constituent")
        self.key = np.ascontiguousarray(self.tree.index, np.int32)
        self.bits = np.ascontiguousarray(self.tree.sign < 0., np.uint8)
        if self.bits.shape != (512, 32) or self.key.max() >= 128 or self.key.min() < 0:
            raise ValueError("Unexpected leaf representation")

    def top(self, g, limit):
        if g.shape != (128,) or not 1 <= limit <= 4096 or not np.all(np.isfinite(g)):
            raise ValueError("Expected a finite 128-vector and list size in 1..4096")
        fields = np.ascontiguousarray(g.reshape(32, 2, 2).T@self.tree.sign.T, dtype=np.float64)
        scores, bits = np.empty(limit), np.empty((limit, 128), np.uint8)
        library().top_left(fields, self.key, self.bits, limit, bits, scores)
        return bits, scores


@lru_cache(maxsize=4)
def left_law(payload):
    return Left(radio.PolarCode(payload, 256, 16, 128))


def field(llr, fixed):
    x, y = llr.reshape(2, 128)/2.
    g = (np.logaddexp(x+y, -x-y)-np.logaddexp(x-y, y-x))/2
    if fixed:
        g[0] = y[0]
    return g


def extend(code, llr, bits, metric):
    size = len(bits)
    if not (1 <= size <= 4096 and bits.shape == (size, 128) and metric.shape == (size,) and code.n == 256):
        raise ValueError("Invalid left list")
    right = np.ascontiguousarray(llr[128:]+(1.-2.*bits)*llr[:128], dtype=np.float64)
    costs = np.array(metric, dtype=float, copy=True, order="C")
    origin, u = np.empty(size, np.int32), np.empty_like(bits, np.uint8, order="C")
    frozen = np.ascontiguousarray(code.frozen[128:], np.uint8)
    if frozen.shape != (128,) or right.shape != u.shape or not np.isfinite(right).all() or not np.isfinite(costs).all():
        raise ValueError("Invalid right traversal input")
    n = library().right_list(right, frozen, size, isinstance(code, scl.RepetitionPolarCode), costs, origin, u)
    if n != size or origin.min() < 0 or origin.max() >= n:
        raise ArithmeticError("Invalid traversal output")
    left_u = polar_transform(bits)[origin, :][:, ~code.frozen[:128]]
    data = np.column_stack((left_u, u[:, ~code.frozen[128:]]))
    return data, costs


def anchored(code, llr, fixed=True):
    if code.n != 256 or code.crc_bits != 16 or llr.shape != (256,):
        raise ValueError("Expected CRC16 polar 256")
    law = left_law(code.payload_bits)
    if not np.array_equal(code.information[:22], radio_left(code.payload_bits)) or np.count_nonzero(~code.frozen[:128]) != 22:
        raise ValueError("Left code does not match the tree")
    if fixed:
        # The CRC16 polynomial contains an even number of terms. All legal packets have sign +1 at the first position.
        llr = llr.copy()
        llr[0] = 1024.
    g = field(llr, fixed)
    bits, scores = law.top(g, code.list_size)
    data, costs = extend(code, llr, bits, np.logaddexp(g, -g).sum()-scores)
    valid = np.bitwise_xor.reduce(data*scl._syndromes(code.payload_bits, code.crc_bits), axis=1) == 0
    ix = np.flatnonzero(valid)
    ix = ix[np.argsort(costs[ix], kind="stable")]
    return data[ix, :code.payload_bits], costs[ix]


@lru_cache(maxsize=4)
def radio_left(payload):
    return radio.PolarCode(payload, 256, 16, 128).information[:22]


def conventional(code, g):
    size = code.list_size
    frozen = np.ascontiguousarray(code.frozen[:128], np.uint8)
    if frozen.shape != (128,) or g.shape != (128,) or not 1 <= size <= 4096:
        raise ValueError("Expected length-128 left traversal")
    u, metrics = np.empty((size, 128), np.uint8), np.empty(size)
    paths = scl._kernel()(np.ascontiguousarray(2*g, dtype=float), frozen, 128, size,
                          isinstance(code, scl.RepetitionPolarCode), u, metrics)
    return polar_transform(u[:paths]), metrics[:paths]
