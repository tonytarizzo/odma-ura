"""Transfer two coding conventions to the first Gaussian shortlist, without using the archived implementation."""
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from blind import geometry, radio, scl
from baselines.polar import _RELIABILITY
from tin_control import shortlist_energy


@contextmanager
def rules():
    # Dropping both log-sum corrections gives the min-sum f operation and hard disagreement cost.
    exact = scl._kernel()
    original = scl.BINARY
    line = "return std::log1p(std::exp(-std::abs(x)));"
    source = scl.SOURCE.read_text()
    if source.count(line) != 1:
        raise RuntimeError("Check the correction in the 046 kernel")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"maxlog.cpp"
        path.write_text(source.replace(line, "return 0.;"))
        flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared"]
        if sys.platform == "darwin":
            sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
            flags.extend(["-nostdinc++", "-isystem", sdk+"/usr/include/c++/v1"])
        target = path.with_suffix(".so")
        subprocess.run([os.environ.get("CXX","c++"), *flags, path, "-o", target], check=True)
        scl.BINARY = target
        scl._kernel.cache_clear()
        try:
            yield [exact, scl._kernel()]
        finally:
            scl.BINARY = original
            scl._kernel.cache_clear()


def first(code, llr, kernel):
    # Retain the entire small list for an independent check against channel-domain costs.
    n, size = code.n, code.list_size
    u, values = np.empty((size,n), np.uint8), np.empty(size)
    paths = kernel(llr, np.ascontiguousarray(code.frozen, np.uint8), n, size, 0, u, values)
    data = u[:paths, code.information]
    parity = scl._syndromes(code.payload_bits, code.crc_bits)
    valid = np.bitwise_xor.reduce(data*parity, axis=1) == 0
    if valid.any():
        i = np.argmin(np.where(valid, values[:paths], np.inf))
        return data[i, :code.payload_bits], float(values[i])
    return None, None


def trial(seed, kernels):
    model = geometry(seed, "base")
    k = 250
    result = []
    for ordering in ("sorted", "reliability"):
        code = model.code
        if ordering == "reliability":
            order = _RELIABILITY[_RELIABILITY < code.n][-code.k:]
            np.testing.assert_array_equal(np.sort(order), code.information)
            code.information = order.copy()
        obs, labels = radio.transmit(model, 0, seed, k, 2.70)
        imaginary = np.random.default_rng([390274, seed, 0]).standard_normal(model.n)*np.sqrt(obs.noise_var)
        rank = np.hypot(obs.y, imaginary)[model.positions].sum(1)
        patterns = np.argsort(-rank, kind="stable")[:k+5]
        power = shortlist_energy(model, patterns)
        shortlist = set(patterns)
        hit = sum((w >> model.b) in shortlist for w in labels)
        actions = [Counter(), Counter()]
        for p in patterns:
            at, a = model.positions[p], model.amplitudes[p]
            llr = 2*a*obs.y[at]/(obs.noise_var+(power[at]-a*a))
            for j, kernel in enumerate(kernels):
                payload, cost = first(code, llr, kernel)
                if payload is None:
                    continue
                w = model.word(p,payload)
                actions[j][w] += 1
                mismatch = (2.*code.encode(payload)-1)*llr
                expected = np.maximum(mismatch,0.).sum() if j else np.logaddexp(0.,mismatch).sum()
                np.testing.assert_allclose(cost, expected, atol=1e-9, rtol=1e-10)
        for action in actions:
            s = radio.score(labels,action)
            result.append([hit,k-s["miss"],s["false"]])
    return result


if __name__ == "__main__":
    with rules() as kernels:
        x = np.array([trial(seed,kernels) for seed in range(5218101,5218125)])
    print("24 first shortlists, K250 2.70 dB. In shortlist / recovered / false copies")
    names = ("sorted exact","sorted min-sum","reliability exact","reliability min-sum")
    w = np.random.default_rng(5218).multinomial(24, np.full(24,1/24), 10000)/24
    for name, row in zip(names, x.transpose(1,0,2)):
        delta = row[:,1]-x[:,0,1]
        print(name, row.sum(0), "change in recovered per frame", delta.mean(), np.quantile(w@delta,[.025,.975]))
