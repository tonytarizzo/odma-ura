"""Extrinsic channel log likelihoods for a sparse sum with at most four amplitudes."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).with_name("sites.cpp")
LIB = SOURCE.parents[2]/"results/dec53_joint/sites.so"


def build():
    LIB.parent.mkdir(parents=True,exist_ok=True)
    flags = ["-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC"]
    if sys.platform=="darwin":
        sdk = subprocess.check_output(["xcrun","--show-sdk-path"],text=True).strip()
        flags.extend(["-nostdinc++","-isystem",sdk+"/usr/include/c++/v1"])
    subprocess.run([os.environ.get("CXX","c++"),*flags,SOURCE,"-o",LIB],check=True)
    kernel.cache_clear()


@lru_cache(maxsize=1)
def kernel():
    if LIB.stat().st_mtime_ns<SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Rebuild sites.cpp with joint_sites.py")
    f = ctypes.CDLL(str(LIB)).sites
    i = np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    d = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int,i,i,i,d,d,d,d,d]
    f.restype = None
    return f


class Sites:
    def __init__(self, at, amplitude, y, variance):
        self.at = at
        self.y,self.v = (np.ascontiguousarray(x,dtype=float) for x in (y,variance))
        if self.y.ndim!=1 or self.y.shape!=self.v.shape or not np.all(self.v>0.) or not np.isfinite(self.v+self.y).all():
            raise ValueError("Invalid channel")
        if not np.issubdtype(at.dtype,np.integer) or at.min()<0 or at.max()>=len(y) or at.size>=2**30:
            raise ValueError("Invalid incidence array")
        a,group = np.unique(np.broadcast_to(amplitude,at.shape).ravel(),return_inverse=True)
        if not 1<=len(a)<=4 or not np.all(np.isfinite(a)&(a>0.)):
            raise ValueError("Expected one to four positive amplitudes")
        self.levels = np.pad(a.astype(float),(0,4-len(a)))
        self.cls = group.astype(np.int32)
        self.ptr = np.r_[0,np.bincount(at.ravel(),minlength=len(y))].cumsum().astype(np.int32)
        self.index = np.argsort(at.ravel(),kind="stable").astype(np.int32)

    def __call__(self, prob):
        p = np.ascontiguousarray(prob,dtype=float)
        if p.shape!=(*self.at.shape,3) or np.any(p<0.) or not np.allclose(p.sum(-1),1.,atol=1.e-12,rtol=0.):
            raise ValueError("Expected probabilities on negative, absent and positive")
        out = np.empty_like(p)
        logp = np.log(p,where=p>0.,out=np.full_like(p,-np.inf))
        kernel()(len(self.y),self.ptr,self.index,self.cls,self.levels,logp,self.y,self.v,out)
        if not np.isfinite(out).all():
            raise ArithmeticError("Invalid likelihood")
        return out


if __name__=="__main__":
    build()
