"""An explicit (2,3)-regular, rate-1/3 GF(64) LDPC code for the Yan comparison. No author matrix available."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

SYMBOLS = np.arange(64, dtype=np.uint8)
BITS = ((SYMBOLS[:,None] >> np.arange(5,-1,-1)) & 1).astype(np.uint8)


def field():
    # Polynomial basis x^6 + x + 1. Addition is bitwise XOR.
    powers = [1]
    for _ in range(62):
        a = powers[-1]<<1
        powers.append(a^67 if a>=64 else a)
    if len(set(powers))!=63:
        raise ArithmeticError("Non-primitive element")
    log = np.argsort(powers)
    mult = np.zeros((64,64),np.uint8)
    mult[1:,1:] = np.array(powers)[(log[:,None]+log)%63]
    return mult


MUL = field()


def code():
    # The two rings and spokes of G(14,5) supply a cubic graph. Its edges are the 42 coded symbols.
    edges = [(i,(i+1)%14) for i in range(14)] + [(14+i,14+(i+5)%14) for i in range(14)] + [(i,14+i) for i in range(14)]
    rng = np.random.default_rng(55064)
    h = np.zeros((28,42),np.uint8)
    for j, pair in enumerate(edges):
        h[list(pair),j] = rng.integers(1,64,2)
    reduced, pivots = h.copy(), []
    for j in range(42):
        r = len(pivots)
        candidates = np.flatnonzero(reduced[r:,j])
        if not len(candidates):
            continue
        i = r + candidates[0]
        reduced[[r,i]] = reduced[[i,r]]
        inverse = np.flatnonzero(MUL[reduced[r,j]]==1)[0]
        reduced[r] = MUL[inverse,reduced[r]]
        factor = reduced[:,j].copy()
        factor[r] = 0
        reduced ^= MUL[factor[:,None],reduced[r]]
        pivots.append(j)
    if len(pivots)!=28:
        raise ArithmeticError("Rank-deficient check matrix")
    data = np.setdiff1d(np.arange(42),pivots)
    order = np.r_[data,pivots]
    return h[:,order], reduced[:,data]


H, GEN = code()
CHECK, VAR = np.nonzero(H)
# Edge labels map a variable symbol into that check's sum coordinates.
LABEL = np.ascontiguousarray(MUL[H[CHECK,VAR]])
EDGES = np.ascontiguousarray(np.argsort(VAR).reshape(42,2),np.int32)


def encode(bits):
    data = np.asarray(bits,np.uint8).reshape(-1,14,6) @ (1<<np.arange(5,-1,-1))
    parity = np.bitwise_xor.reduce(MUL[GEN,data[:,None,:]],axis=2)
    return BITS[np.c_[data,parity]].reshape(len(data),252)


@lru_cache
def build():
    with TemporaryDirectory() as folder:
        lib = Path(folder)/"gf64.so"
        flags = ["-std=c++17","-O3","-fPIC","-shared"]
        if sys.platform=="darwin":
            sdk = subprocess.check_output(["xcrun","--show-sdk-path"],text=True).strip()
            flags.extend(["-nostdinc++","-isystem",sdk+"/usr/include/c++/v1"])
        subprocess.run(["c++",*flags,Path(__file__).with_suffix(".cpp"),"-o",lib],check=True)
        fn = ctypes.CDLL(str(lib)).bp
        real = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
        byte = np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
        idx = np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
        fn.argtypes = [ctypes.c_int,ctypes.c_int,byte,idx,real,real,byte,byte,real]
        fn.restype = None
        return fn


def decode(llr, rounds, feedback=None):
    llr = np.ascontiguousarray(llr,dtype=float)
    if llr.ndim!=2 or llr.shape[1]!=252 or not np.isfinite(llr).all() or rounds<1:
        raise ValueError("Expected finite BPSK evidence and positive round count")
    mean = np.empty_like(llr)
    hard = np.empty((len(llr),42),np.uint8)
    valid = np.empty(len(llr),np.uint8)
    shape = (len(llr),84,64)
    if feedback is None:
        feedback = np.ones(shape)
    if feedback.shape!=shape or not feedback.flags.writeable:
        raise ValueError("Invalid BP message workspace")
    build()(len(llr),rounds,LABEL,EDGES,llr,mean,hard,valid,feedback)
    if not np.isfinite(mean).all():
        raise ArithmeticError("Nonfinite GF64 posterior")
    return mean,BITS[hard].reshape(-1,252),valid.astype(bool)
