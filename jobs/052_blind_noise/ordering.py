"""Test two coding conventions in the Gaussian receiver, on the first shortlist or through cancellation."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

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


def shortlist():
    with rules() as kernels:
        x = np.array([trial(seed,kernels) for seed in range(5218101,5218125)])
    print("24 first shortlists, K250 2.70 dB. In shortlist / recovered / false copies")
    names = ("sorted exact","sorted min-sum","reliability exact","reliability min-sum")
    w = np.random.default_rng(5218).multinomial(24, np.full(24,1/24), 10000)/24
    for name, row in zip(names, x.transpose(1,0,2)):
        delta = row[:,1]-x[:,0,1]
        print(name, row.sum(0), "change in recovered per frame", delta.mean(), np.quantile(w@delta,[.025,.975]))


def cancellation(seeds):
    """Use the same polar assignment when transmitting, checking CRC and subtracting accepted packets."""
    import tin_control

    rows = []
    scl.install()
    with rules() as (_, kernel):
        for seed in seeds:
            m = radio.geometry(seed, 0)
            code = m.code
            order = _RELIABILITY[_RELIABILITY < code.n][-code.k:]
            np.testing.assert_array_equal(np.sort(order), code.information)
            code.information = order.copy()
            obs, labels = radio.transmit(m, 0, seed, 250, 2.70)
            imag = np.random.default_rng([390274, seed, 0]).standard_normal(m.n)*np.sqrt(obs.noise_var)
            if scl._kernel() is not kernel:
                raise RuntimeError("Expected the min-sum kernel")
            # The original receiver constructs a new sorted decoder. Reuse this frame's code instead.
            with patch.object(tin_control, "RepetitionPolarCode", lambda *args: code):
                out, meta = tin_control.shortlist_native(radio.project(obs,250), imag)
            stats = radio.score(labels,out)
            rows.append((seed,stats["membership"],stats["false"],stats["length"],meta["calls"]))
    return rows


def full_test(workers):
    import pbs
    from evidence import paired_ci

    seeds = [s for s,(k,_,_) in pbs.schedule().items() if k==250]
    if not 1 <= workers <= len(seeds):
        raise ValueError("Expected one to 32 local workers")
    ref = {r["seed"]:r for r in pbs.prior(seeds) if r["arm"]=="oz" and r["db"]==270}
    if ref.keys()!=set(seeds):
        raise ValueError("Expected all paired K250 paper controls from 048")
    scl.install()
    check = pbs.curves.evaluate(pbs.curves.make_bank(seeds[0]),seeds[0],250,270,"oz")
    if dict(check["action"])!=dict(ref[seeds[0]]["action"]):
        raise ValueError("Unmodified Gaussian receiver disagrees with the archive")
    with ProcessPoolExecutor(workers) as pool:
        chunks = pool.map(cancellation, [seeds[i::workers] for i in range(workers)])
        tested = {s:row for chunk in chunks for s,*row in chunk}
    print("seed, archived miss and false, transferred miss, false, length and calls")
    for s in seeds:
        print(s,ref[s]["final"]["membership"],ref[s]["final"]["false"],*tested[s])
    old = np.array([ref[s]["final"]["membership"] for s in seeds])/250
    new = np.array([tested[s][0] for s in seeds])/250
    print("K250 at 2.70 dB. Membership miss % before / after",100*old.mean(),100*new.mean())
    print("Paired change in percentage points, 95% interval",100*(new-old).mean(),paired_ci(100*(new-old)))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--sic", action="store_true", help="Full Gaussian cancellation on the Job 051 panel at 2.70 dB")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if args.sic:
        full_test(args.workers)
    else:
        shortlist()
