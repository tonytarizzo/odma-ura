"""Thin-traffic alternative. The same public dictionary serves every load and neither route has access to K."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
import sys
from time import perf_counter

import numpy as np
from scipy.special import ndtri

from receiver import OUT, paired, power, radio, scl, waveforms
from curve_stats import verify


def run(scenario, *, width):
    if width not in (0, 1, 4) or scenario.slots:
        raise ValueError("Expected a pilot-free bank with one of the scheduled scans")
    from receiver import run as baseline
    obs = scenario
    if not width or paired.sparse.route(obs):
        return baseline(obs, method="one")
    m, y = obs.model, obs.y.copy()
    z = -ndtri(paired.sparse.ALPHA/(2**m.B))
    sc = copy(m.code)
    sc.list_size = 1
    out, calls = Counter(), Counter()
    for _ in range(16):
        energies = np.square(y)[m.positions].sum(1)
        candidate = None
        for _ in range(width):
            p = int(energies.argmax())
            energies[p] = -np.inf
            at = m.positions[p]
            llr = 2*m.amplitudes[p]*y[at]/obs.noise_var
            # Keep both the input and the sequence of widths identical to the legacy scan.
            for code in (sc, m.code):
                calls[code.list_size] += 1
                payloads, _ = code.decode_list(llr)
                if len(payloads):
                    break
            if not len(payloads):
                continue
            word = m.word(p, payloads[0])
            x = m.symbols(word)[1]
            if x@y[at] >= z*np.sqrt(obs.noise_var*(x@x)):
                candidate = word
                y[at] -= x
                out[word] += 1
                break
        if candidate is None:
            break
    return out, dict(calls=dict(calls), estimate=out.total(), heavy=False)


def schedule():
    for b in range(12):
        cases = [(220, k) for k in (0, 1, 2, 4, 8)] if b < 8 else [(db, k) for db in (160,280) for k in (1,2,4)]
        for i, (db,k) in enumerate(cases*(12 if b < 8 else 8)):
            yield 5107001+100*b+i, 5109001+b, k, db


def block(b):
    start = perf_counter()
    model = power.geometry(b, "unaware")
    setup = perf_counter()-start
    waveforms.check(model)
    rows = []
    for seed, bank, k, db in schedule():
        if bank != b:
            continue
        obs, labels = radio.transmit(model, 0, seed, k, db/100)
        heavy = bool(paired.sparse.route(obs))
        parent = None
        for w in np.random.default_rng(seed).permutation([0, 1, 4]):
            if not heavy or parent is None:
                start = perf_counter()
                counts, meta = run(obs, width=int(w))
                elapsed = perf_counter()-start
                parent = dict(seed=seed, bank_seed=bank, k=k, db=db, seconds=elapsed, setup=setup, routed=heavy,
                              estimate=meta["estimate"], calls=meta["calls"], action=sorted(counts.items()),
                              final=radio.score(labels, counts))
            rows.append(dict(parent, arm=str(w)))
    return rows


def report(rows):
    expected = {(s,b,k,db,str(w)) for s,b,k,db in schedule() for w in (0,1,4)}
    for r in rows:
        verify(r)
        expected.remove((r["seed"], r["bank_seed"], r["k"], r["db"], r["arm"]))
    assert not expected
    for db,k in sorted({(r["db"],r["k"]) for r in rows}):
        for w in ("0","1","4"):
            g = [r for r in rows if (r["db"],r["k"],r["arm"]) == (db,k,w)]
            a = np.array(list(map(verify, g)))
            print(db, k, w, len(g), sum(r["routed"] for r in g), "miss,false", a[:,19:21].sum(0).astype(int),
                  "mean/p95 s, SC, SCL128", np.round([a[:,11].mean(),np.quantile(a[:,11],.95),*a[:,[17,12]].mean(0)],4))


def cap_log(n, cosine):
    """Upper bound on a one-sided spherical cap. Use logs even when its probability underflows."""
    from scipy.special import betaln
    if cosine <= 0:
        return 0.
    if cosine >= 1:
        raise ArithmeticError("Degenerate angle in a continuous observation")
    b = (n-1)/2
    return min(0., b*np.log1p(-cosine*cosine)-np.log(2*b*cosine)-betaln(b, .5))


def certificate(model, observation, action, alpha=.0002):
    """Protect the event of a nonempty return under spherical Gaussian noise alone, even after adaptive decoding."""
    from math import lgamma
    total = sum(action.values())
    if not total:
        return True
    x = np.zeros_like(observation)
    for w, count in action.items():
        p, wave = model.symbols(w)
        x[model.positions[p]] += wave*count
    denom = np.sqrt((x@x)*(observation@observation))
    if not denom:
        return False
    angle = x@observation/denom
    logsize = total*model.B*np.log(2.)-lgamma(total+1)+total*(total-1)/(2*2**model.B)
    return bool(cap_log(model.n, angle)+logsize+np.log(total*(total+1)/alpha) < -1.e-7)


def sensitivity():
    from scipy.special import betainc, ndtr
    from scipy.stats import chi2
    from scipy.optimize import brentq
    for n in (9, 72, 30000):
        for c in np.arange(.01, 1., .01):
            true = .5*betainc((n-1)/2, .5, 1-c*c)
            assert true <= np.exp(cap_log(n,c)+1.e-8)+1.e-305
    alpha = paired.sparse.ALPHA
    for db in [1.6, 2.2, 3., 3.5]:
        v = 1/(200*10**(db/10))
        start = paired.sparse.threshold(v)
        mask = chi2.isf(alpha/(2**15), 256)
        word = -ndtri(alpha/(2**100))
        def upper(t, matched):
            scan = (2.**100)*ndtr(-word/np.sqrt(t)) if matched else (2**15)*chi2.sf(mask/t, 256)
            return chi2.sf(start/t, 30000)+scan
        print("dB, variance ratios at 1% bound, apparent excess at 1% low variance", db,
              [brentq(lambda t: upper(t, rule)-.01, 1., 1.2) for rule in (False, True)], 300*v)


def checked(thin=False):
    from evidence51 import MAIN, rows
    from collections import defaultdict
    sensitivity()
    by_bank = defaultdict(list)
    if thin:
        with (OUT/"light.jsonl").open() as f:
            for r in map(json.loads, f):
                verify(r)
                by_bank[r["bank_seed"]].append((r["arm"], r))
    else:
        for panel in ("curve", "range", "repeat", "sparse"):
            for row in rows(panel, ["all" if panel == "sparse" else "systems"]):
                if row["arm"] == MAIN:
                    by_bank[row["bank_seed"]].append((panel, row))
    for bank, tasks in by_bank.items():
        model = power.geometry(bank, "unaware")
        for panel, r in tasks:
            obs, labels = radio.transmit(model, 0, r["seed"], r["k"], r["db"]/100)
            action = dict(r["action"])
            start = perf_counter()
            ok = certificate(model, obs.y, action)
            extra = perf_counter()-start
            assert radio.score(labels, action) == r["final"]
            yield dict(panel=panel, seed=r["seed"], db=r["db"], k=r["k"], final=r["final"], extra=extra,
                       seconds=r["setup"]+r["seconds"]+extra, ok=ok)


def summarize(records):
    def group(key, batch):
        failed = [r for r in batch if not r["ok"]]
        def severe(r):
            return r["k"] > 0 and 2*r["final"]["miss"] >= r["k"]
        def risks(r):
            f = r["final"]
            return [f["miss"]/max(1,r["k"]), f["false"]/max(1,f["length"])]
        a = np.array([risks(r) for r in batch])
        b = np.array([risks(r) if r["ok"] else [1.,0.] for r in batch])
        print(key, len(batch), "rejected, severe rejected, all severe", len(failed), sum(map(severe, failed)),
              sum(map(severe, batch)), "correct, wrong refused",
              sum(r["final"]["length"]-r["final"]["false"] for r in failed), sum(r["final"]["false"] for r in failed),
              "rates %", np.round(100*np.r_[a.mean(0), b.mean(0)], 4))
    group("all", records)
    for p in sorted({r["panel"] for r in records}):
        sub = [r for r in records if r["panel"] == p]
        group(p, sub)
        for k,d in sorted(set((r["k"], r["db"]) for r in sub)):
            group((k,d), [r for r in sub if (r["k"],r["db"]) == (k,d)])
    print("mean + p95 extra", np.mean([r["extra"] for r in records]), np.quantile([r["extra"] for r in records],.95))


if __name__ == "__main__":
    if "--certify" in sys.argv:
        summarize(list(checked("--light" in sys.argv)))
        raise SystemExit
    path = OUT/"light.jsonl"
    if len(sys.argv)>1:
        with path.open("x") as f, ProcessPoolExecutor(int(sys.argv[1]), initializer=scl.install) as pool:
            for records in pool.map(block, sorted({b for _,b,_,_ in schedule()})):
                for r in records:
                    print(json.dumps(r, allow_nan=False), file=f, flush=True)
    report(list(map(json.loads, path.open())))
