"""Optional compiled SCL for the local Job 046 process. Run this file once to build and verify, then call install()."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode, append_crc
from framework.polar_repetition_scl import RepetitionPolarCode

SOURCE = Path(__file__).with_suffix(".cpp")
BINARY = ROOT / "results/dec46_unknown_load/fast_scl.so"


@lru_cache
def _kernel():
    if BINARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Rebuild with uv run python jobs/046_unknown_load/fast_scl.py")
    f = ctypes.CDLL(str(BINARY)).decode
    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    bits = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    f.argtypes = [real, bits, ctypes.c_int, ctypes.c_int, ctypes.c_int, bits, real]
    f.restype = ctypes.c_int
    return f


@lru_cache
def _syndromes(length, crc):
    # Pack one CRC syndrome per information-bit toggle, using the existing linear CRC implementation.
    parity = append_crc(np.eye(length, dtype=np.uint8), crc)[:, length:]
    return np.vstack((parity, np.eye(crc, dtype=np.uint8))) @ (1 << np.arange(crc, dtype=np.uint16))


def decode_list(self, llr):
    llr = np.ascontiguousarray(llr, dtype=np.float64)
    n, limit = self.n, self.list_size
    if n < 2 or n > 512 or n & (n-1) or not 1 <= limit <= 4096 or self.frozen.shape != (n,):
        raise ValueError("Job 046 SCL requires a polar mother code of length <=512 and list size <=4096")
    if llr.shape != (n,) or not np.isfinite(llr).all():
        raise ValueError("Expected one finite LLR per coded bit")
    u, metrics = np.empty((limit, n), np.uint8), np.empty(limit)
    frozen = np.ascontiguousarray(self.frozen, np.uint8)
    paths = _kernel()(llr, frozen, n, limit, isinstance(self, RepetitionPolarCode), u, metrics)
    data = u[:paths, self.information]
    valid = np.bitwise_xor.reduce(data * _syndromes(self.payload_bits, self.crc_bits), axis=1) == 0
    selected = np.flatnonzero(valid)
    selected = selected[np.argsort(metrics[selected], kind="stable")]
    return data[selected, :self.payload_bits], metrics[selected]


def install():
    _kernel()
    PolarCode.decode_list = RepetitionPolarCode.decode_list = decode_list


def check():
    start = perf_counter()
    _kernel()
    print("Shared library load (s):", round(perf_counter()-start, 5))
    rng = np.random.default_rng(461102)
    for cls, limit, trials in [(RepetitionPolarCode, 128, 32), (PolarCode, 128, 32), (PolarCode, 512, 6), (PolarCode, 4096, 2)]:
        code = cls(86, 256, 16, limit)
        # Identical information set without CRC filtering exposes all retained paths and their order.
        raw = cls(102, 256, 0, limit)
        assert np.array_equal(raw.information, code.information)
        reference = compiled = 0.
        valid = 0
        for i in range(trials):
            bits = rng.integers(0, 2, 86, dtype=np.uint8)
            amplitude = np.sqrt((.64, .92, 1.44)[i % 3] / 256)
            variance = 1/(200*10**.27) + (0, 15, 75, 249)[i % 4]/30000
            observation = amplitude*(1.-2.*code.encode(bits)) + rng.normal(0, np.sqrt(variance), 256)
            llr = 2*amplitude*observation/variance
            if i % 3 == 1:
                llr[0] = 0.
            if i == 2:
                llr[:] = 0.
            for decoder in (code, raw):
                t = perf_counter()
                p, m = decoder.decode_list(llr)
                reference += perf_counter()-t
                t = perf_counter()
                q, z = decode_list(decoder, llr)
                compiled += perf_counter()-t
                np.testing.assert_array_equal(p, q)
                np.testing.assert_array_equal(m, z)
                valid += len(p) if decoder is code else 0
        print(cls.__name__, limit, trials, "queries,", valid, "valid, ms/query (reference, compiled), speedup:",
              round(reference*500/trials, 3), round(compiled*500/trials, 3), round(reference/compiled, 2))


if __name__ == "__main__":
    BINARY.parent.mkdir(exist_ok=True, parents=True)
    flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        flags.extend(["-nostdinc++", "-isystem", sdk + "/usr/include/c++/v1"])
    subprocess.run(["clang++", *flags, SOURCE, "-o", BINARY], check=True)
    check()
