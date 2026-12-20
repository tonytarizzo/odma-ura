"""Common random draws as in Job 054. The receiver sees only its public bank, samples and declared inputs."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"jobs/054_fading")]
import service54 as s


@dataclass(frozen=True)
class Frame:
    bank: object
    y: np.ndarray
    n0: float
    known_k: int | None = None
    real: bool = False


def patterns(rng, size, n, weight):
    """Uniform random incidence stubs, then degree-preserving switches to remove parallel edges."""
    sites = np.arange(size*weight, dtype=np.int32) % n
    rng.shuffle(sites)
    sites = sites.reshape(size, weight)
    for _ in range(20):
        sites.sort(axis=1)
        i, j = np.where(sites[:, :-1] == sites[:, 1:])
        if not len(i):
            return sites
        # Disjoint swaps, preserving every column total. Another pass catches newly created duplicates.
        flat = i*weight+j
        pool = rng.choice(sites.size, size=len(flat)*2, replace=False)
        partner = pool[~np.isin(pool, flat)][:len(flat)]
        sites.flat[flat], sites.flat[partner] = sites.flat[partner].copy(), sites.flat[flat].copy()
    raise RuntimeError("Pattern bank still has parallel edges")


def draws(seed, k, bits, n, m, real=False):
    words = s.words(seed, k, bits)
    noise = np.random.default_rng([46102, seed]).standard_normal((2*m,n)).T
    if real:
        return words, np.ones((k, 1)), noise[:, :1]
    return words, s.f.complex_view(s.f.channels(seed, k, m, "rayleigh")), s.f.complex_view(noise)


def suffix(words, bits):
    width = (bits+7)//8
    raw = b"".join((w % (1<<bits)).to_bytes(width, "big") for w in words)
    return np.unpackbits(np.frombuffer(raw, np.uint8).reshape(len(words), width), axis=1)[:, -bits:]


def pack(row):
    return int.from_bytes(np.packbits(row), "big") >> (-len(row) % 8)


def score(words, counts):
    truth, output = set(words), set(counts)
    miss, false = sum(w not in output for w in words), len(output-truth)
    return dict(sent=len(words), length=len(output), miss=miss, false=false,
                combined=miss/max(1,len(words)) + false/max(1,len(output)))
