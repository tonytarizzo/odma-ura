"""Most reliable independent columns of the full CRC-polar code. Fixed length 256."""
import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from blind import OUT

SOURCE = Path(__file__).with_suffix(".cpp")
BINARY = OUT/"stability/basis_search.so"


def build(directory=BINARY.parent):
    global BINARY
    BINARY = Path(directory)/"basis_search.so"
    BINARY.parent.mkdir(exist_ok=True,parents=True)
    flags = ["-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun","--show-sdk-path"],text=True).strip()
        flags.extend(["-nostdinc++","-isystem",sdk+"/usr/include/c++/v1"])
    subprocess.run([os.environ.get("CXX","c++"),*flags,SOURCE,"-o",BINARY],check=True)
    kernel.cache_clear()


@lru_cache(maxsize=1)
def kernel():
    if BINARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Rebuild the basis search using basis.py")
    f = ctypes.CDLL(str(BINARY)).basis
    ptr = np.ctypeslib.ndpointer
    f.argtypes = [ptr(np.uint64,flags="C_CONTIGUOUS"),ctypes.c_int,ptr(np.float64,flags="C_CONTIGUOUS"),
                  ctypes.c_int,ptr(np.uint8,flags="C_CONTIGUOUS")]
    f.restype = ctypes.c_double
    return f


def generator(code):
    g = code.encode(np.eye(code.payload_bits,dtype=np.uint8))
    if g.shape != (code.payload_bits,256):
        raise ValueError("Expected a length-256 code")
    return np.packbits(g,axis=1,bitorder="little").view("<u8").astype(np.uint64,copy=False)


def search(g,llr,depth):
    if llr.shape != (256,) or not np.isfinite(llr).all() or g.shape != (len(g),4):
        raise ValueError("Invalid generator or channel")
    payload = np.empty(len(g),np.uint8)
    cost = kernel()(g,len(g),np.ascontiguousarray(llr,dtype=float),depth,payload)
    if cost < 0.:
        raise ValueError("Unsupported order or rank-deficient generator")
    return payload,cost


if __name__=="__main__":
    build()
