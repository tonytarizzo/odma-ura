"""Replay the frozen NumPy noise draw for the independent readback of Linux HPC receipts.

On macOS, use OpenJDK 11 StrictMath.log1p (fdlibm 5.3) in NumPy's ziggurat tail.
The frozen receiver, producer and stored hashes are unchanged. No JDK code is copied here.
The macOS readback needs the system C compiler and an architecture-matched JDK 11.
"""

import ctypes
from functools import cache
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


@cache
def _darwin_fill():
    java = Path(subprocess.check_output(['/usr/libexec/java_home', '-v', '11'], text=True).strip()) / 'lib'
    archive = Path(np.__file__).resolve().parent / 'random/lib/libnpyrandom.a'
    # Bind only this independent sampler's log1p symbol. Python and the receiver keep their original math libraries.
    shim = ('extern double Java_java_lang_StrictMath_log1p(void *, void *, double);\n'
            'double log1p(double x) { return Java_java_lang_StrictMath_log1p(0, 0, x); }\n')
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / 'log1p.c'
        library = Path(directory) / 'noise.dylib'
        source.write_text(shim)
        subprocess.run(['cc', '-dynamiclib', str(source), '-Wl,-u,_random_standard_normal_fill', str(archive),
                        f'-L{java}', '-ljava', '-Xlinker', '-rpath', '-Xlinker', str(java), '-Xlinker', '-rpath',
                        '-Xlinker', str(java / 'server'), '-Wl,-undefined,dynamic_lookup', '-o', str(library)], check=True)
        fill = ctypes.CDLL(str(library)).random_standard_normal_fill
    fill.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p]
    fill.restype = None
    return fill


def standard_normal(rng, n):
    if sys.platform != 'darwin':
        return rng.standard_normal(n)
    out = np.empty(n, dtype=np.float64)
    _darwin_fill()(rng.bit_generator.ctypes.bit_generator, n, out.ctypes.data)
    return out


def noise_hash(k, seed):
    rng = np.random.default_rng([671129, seed, 0])
    rng.integers(2, size=(k, 100), dtype=np.uint8)
    return hashlib.sha256(standard_normal(rng, 30000)).hexdigest()
