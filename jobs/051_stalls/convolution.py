"""All signed short-list interferers, with Gaussian background from the rest."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from receiver import JOB, OUT, feedback

SOURCE = JOB/"convolve.cpp"
BINARY = OUT/"build"/"messages.so"


def compile_kernel(dest):
    global BINARY
    BINARY = Path(dest)/"messages.so"
    BINARY.parent.mkdir(exist_ok=True, parents=True)
    flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        flags.extend(["-nostdinc++", "-isystem", sdk+"/usr/include/c++/v1"])
    subprocess.run([os.environ.get("CXX", "c++"), *flags, SOURCE, JOB/"left.cpp", JOB/"refine.cpp", "-o", BINARY], check=True)


@lru_cache(maxsize=1)
def kernel():
    sources = (SOURCE, JOB/"left.cpp", JOB/"refine.cpp", JOB.parent/"046_unknown_load/fast_scl.cpp")
    if not BINARY.exists() or BINARY.stat().st_mtime_ns < max(f.stat().st_mtime_ns for f in sources):
        raise RuntimeError("Rebuild with uv run python jobs/051_stalls/convolution.py")
    f = ctypes.CDLL(str(BINARY)).marginal
    index = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    mask = np.ctypeslib.ndpointer(bool, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, ctypes.c_int, index, index, index, index, real, real, real, mask, real, real, real]
    f.restype = ctypes.c_int
    return f


class AllSigned(feedback.Feedback):
    def update_messages(self, messages, method):
        super().update_messages(messages, method)
        m = self.model
        idx = np.fromiter(messages, int)
        self.lookup = {p: j for j, p in enumerate(idx)}
        self.site = m.positions[idx].astype(np.int32)
        self.prob = self.pi[idx]
        self.signed = np.stack([messages[p][0] for p in idx])
        self.signed[:, 0] = 1.
        a = m.amplitudes[idx]
        levels, g = np.unique(a[:, 0], return_inverse=True)
        if len(levels) > 3 or not np.all(a == a[:, :1]):
            raise ValueError("Expected flat powers in at most three classes")
        self.levels = np.pad(levels, (0, 3-len(levels)))
        self.group = g.astype(np.int32)
        self.order = np.argsort(self.site.ravel(), kind="stable").astype(np.int32)
        self.ptr = np.r_[0, np.bincount(self.site.ravel(), minlength=m.n)].cumsum().astype(np.int32)
        self.removed = np.zeros(len(idx), bool)
        mu = a*self.prob*self.signed
        self.background = self.mean-np.bincount(self.site.ravel(), mu.ravel(), minlength=m.n)
        v = a*a*self.prob-mu*mu
        self.rest = self.var-np.bincount(self.site.ravel(), v.ravel(), minlength=m.n)
        if not np.all(self.rest >= self.noise-1e-12):
            raise ArithmeticError("Invalid background variance")

    def identify(self, p):
        self.removed[self.lookup[p]] = True
        super().identify(p)

    def components(self, t, at):
        return self.removed, self.y[at]-self.background[at], self.rest[at]

    def llr(self, p, discrete):
        if not discrete:
            raise ValueError("Discrete channel required")
        t = self.lookup[p]
        at = self.site[t]
        removed, u, v = self.components(t, at)
        out = np.empty((3, len(at)))
        bad = kernel()(len(at), t, at, self.ptr, self.order, self.group, self.levels, self.prob, self.signed,
                       removed, u, v, out)
        if bad:
            raise FloatingPointError(f"Density too small at chip {bad-1}")
        self.positive = (out[0]-out[1]).sum()
        return out[0]-out[2]


if __name__ == "__main__":
    compile_kernel(BINARY.parent)
    kernel()
