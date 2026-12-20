"""Collect Eq. 25 on discarded paths of the unchanged Job 046 kernel. Check against Job 042 in test_compare.py."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from common import s
from baselines.polar import polar_transform


@lru_cache
def build():
    # At a branching node the final leaf is the only free input. suffix counts frozen leaves after it.
    source = s.f.fast_scl.SOURCE.read_text()
    hook = """
            const int end = node*n + n - full_size;
            if (keep < 2*paths) {
                double best = branch[index[keep]], sum = 0;
                for (int p=keep;p<2*paths;++p) sum += std::exp(best-branch[index[p]]);
                lost[end-1] = std::log(sum)-best;
            }
    """
    for old,new in [('struct Decoder {','struct Decoder {\n    int full_size; double *lost;'),
                    ('std::sort(index.begin()',hook+'            std::sort(index.begin()'),
                    ('Decoder decoder{limit,','Decoder decoder{n, metric+limit, limit,')]:
        if source.count(old)!=1:
            raise RuntimeError("Review instrumentation against Job 046")
        source = source.replace(old,new)
    with TemporaryDirectory() as tmp:
        src = Path(tmp)/"soft.cpp"
        src.write_text(source)
        flags = ["-std=c++17","-O3","-shared","-fPIC","-ffp-contract=off"]
        if sys.platform == "darwin":
            sdk = subprocess.check_output(["xcrun","--show-sdk-path"],text=True).strip()
            flags.extend(["-nostdinc++","-isystem",sdk+"/usr/include/c++/v1"])
        binary = src.with_suffix(".so")
        subprocess.run(["c++",*flags,src,"-o",binary],check=True)
        fn = ctypes.CDLL(str(binary)).decode
        real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        bits = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        fn.argtypes = [real,bits,ctypes.c_int,ctypes.c_int,ctypes.c_int,bits,real]
        fn.restype = ctypes.c_int
        return fn


def posterior(code, llrs, *, ca=None):
    if llrs.ndim!=2 or llrs.shape[1]!=256 or code.n!=256 or not np.isfinite(llrs).all():
        raise ValueError("Expected finite 256-chip observations")
    fn = build()
    width = code.list_size
    u = np.empty((width,256), np.uint8)
    costs = np.empty(width+256)
    penalty = np.cumsum(code.frozen[::-1])[::-1]*np.log(2)
    means = np.empty_like(llrs, dtype=float)
    if ca is not None:
        from fast_scl import _syndromes
        checks = _syndromes(code.payload_bits,code.crc_bits)
    for i, row in enumerate(np.ascontiguousarray(llrs, dtype=float)):
        costs[width:] = -np.inf
        n = fn(row,code.frozen.view(np.uint8),256,width,1,u,costs)
        if ca is not None:
            data = u[:n,code.information]
            valid = np.flatnonzero(np.bitwise_xor.reduce(data*checks,axis=1)==0)
            ca.append(data[valid[0],:code.payload_bits].copy() if len(valid) else None)
        lost = np.logaddexp.reduce(costs[width:]-penalty)
        total = np.logaddexp(lost,np.logaddexp.reduce(-costs[:n]))
        signs = 1.-2.*polar_transform(u[:n])
        means[i] = np.exp(-costs[:n]-total)@signs + np.exp(lost-total)*np.tanh(row/2.)
    return np.clip(means,-1,1)
