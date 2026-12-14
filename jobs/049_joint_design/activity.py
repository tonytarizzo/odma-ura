"""Count comparisons. The post-processing study keeps reports fixed. A separate shared pilot changes the signal."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from unittest.mock import patch
from itertools import product
import json
from time import perf_counter

import numpy as np
from scipy.optimize import nnls
from scipy.stats import chi2

from panels import OUT, PANELS, FINAL, WINNER
from residual import subtract
from trials import paired, radio, verify, waveforms

CHECKS = dict(primary=(220, 250), repeat=(222, 247), lower=(220,), sparse=(250,), range=(250,))
CHECKS.update(near=(200, 210, 215), shifted=(202, 212, 217))
KNOT = chi2.isf(.05, radio.N)-radio.N


def source(panel):
    return {"near": "primary", "shifted": "repeat"}.get(panel, panel)


def features(obs, counts):
    """Only post-decoding quantities. Keep the sparse route's estimate unchanged."""
    if not paired.sparse.route(obs):
        return np.zeros(3)
    y = subtract(obs, counts)
    q = max(0., y@y-obs.model.n*obs.noise_var)
    a = KNOT*obs.noise_var
    if a >= 80.:
        raise ValueError("Thermal threshold outside the fitted range")
    return np.array([min(q, a), np.clip(q-a, 0, 80.-a), max(q-80., 0.)])


def estimate(obs, counts, slopes):
    return int(np.clip(np.rint(counts.total()+features(obs, counts) @ slopes), 0, radio.MAX_K))


def train():
    paired.fast_scl.install()
    strata = list(product([25, 125, 200, 235, 270, 315], [195, 220, 250, 285]))*2
    with (OUT/"activity-fit.jsonl").open("x") as stream:
        for seed, (k, db) in enumerate(strata, 4908001):
            start = perf_counter()
            m = waveforms.geometry(seed, WINNER)
            waveforms.check(m)
            obs, labels = radio.transmit(m, 0, seed, k, db/100)
            counts, info = waveforms.run(obs, method=FINAL.split(".")[1])
            x = features(obs, counts)
            row = dict(seed=seed, k=k, db=db, raw=info["estimate"], fitted=counts.total(), x=x.tolist(),
                       seconds=perf_counter()-start, final=radio.score(labels, counts))
            print(json.dumps(row), file=stream, flush=True)


def fit():
    rows = list(map(json.loads, (OUT/"activity-fit.jsonl").read_text().splitlines()))
    assert [r["seed"] for r in rows] == list(range(4908001, 4908049))
    return nnls(np.array([r["x"] for r in rows]), np.array([r["k"]-r["fitted"] for r in rows]))[0]


def check(panel):
    slopes = fit()
    dbs, loads = CHECKS[panel], PANELS[source(panel)][1]
    with (OUT/f"{source(panel)}.jsonl").open() as stream:
        records = [r for r in map(json.loads, stream) if r["arm"] == FINAL and r["db"] in dbs]
    table = {(r["seed"], r["db"]): r for r in records}
    assert len(records) == len(table) == len(loads)*len(dbs)
    with (OUT/f"activity-{panel}.jsonl").open("x") as stream:
        for seed, k in loads.items():
            m = waveforms.geometry(seed, WINNER)
            for db in dbs:
                r = table[seed, db]
                verify(r)
                assert r["k"] == k
                obs, _ = radio.transmit(m, 0, seed, k, db/100)
                counts = Counter(dict(r["action"]))
                start = perf_counter()
                pred = estimate(obs, counts, slopes)
                seconds = perf_counter()-start
                x = features(obs, counts)
                unit, weak = [int(np.clip(np.rint(counts.total()+x.sum()/e), 0, radio.MAX_K))
                              for e in (1., m.pattern_energy.min())]
                row = dict(seed=seed, k=k, db=db, raw=r["estimate"], fitted=counts.total(), unit=unit, weak=weak,
                           learned=pred, seconds=seconds)
                print(json.dumps(row), file=stream, flush=True)


def describe(panel):
    rows = list(map(json.loads, (OUT/f"activity-{panel}.jsonl").read_text().splitlines()))
    assert len(rows) == len(CHECKS[panel])*len(PANELS[source(panel)][1])
    for k, db in sorted({(r["k"], r["db"]) for r in rows}):
        sample = [r for r in rows if r["k"] == k and r["db"] == db]
        error = np.array([[r[name]-k for name in ("raw", "fitted", "unit", "weak", "learned")] for r in sample])
        print(panel, k, db, len(sample), "MAE", np.abs(error).mean(0).round(3), "bias", error.mean(0).round(3),
              "max |error|", np.abs(error).max(0), "exact", (error == 0).sum(0))
    print("additional mean seconds", np.mean([r["seconds"] for r in rows]))


def pilot_model(base):
    """Move only the fixed chip. Sorted supports imply no data sign uses physical site zero."""
    peak = base.pattern_energy.max()/base.code.n
    pos = base.positions.copy()
    if (pos[:, 1:] == 0).any():
        raise ValueError("Pilot collides with data")
    pos[:, 0] = 0
    a = np.empty(pos.shape)
    a[:, 0] = np.sqrt(peak)
    a[:, 1:] = np.sqrt((base.pattern_energy-peak)/(base.code.n-1))[:, None]
    return radio.transfer.make_model(base.code, pos, a, base.n)


def data_only(obs):
    if obs.slots != 1:
        raise ValueError("Expected a single shared pilot")
    m = copy(obs.model)
    scale = 1.-m.amplitudes[0, 0]**2
    m.amplitudes = m.amplitudes/np.sqrt(scale)
    m.amplitudes[:, 0] = 0.
    m.mean = np.zeros(m.n)
    m.pattern_energy = np.einsum("ij,ij->i", m.amplitudes, m.amplitudes)
    y = obs.y/np.sqrt(scale)
    y[0] = 0.
    return radio.Observation(m, y, obs.noise_var/scale, 0)


def run(scenario, **params):
    data = data_only(scenario)
    regular = radio.estimate

    def initial(obs):
        # The physical count informs only the initial budget. Later residuals need a different load.
        return regular(scenario if obs is data else obs)

    with patch.object(radio, "estimate", initial):
        return waveforms.run(data, method=FINAL.split(".")[1], **params)


def pilot_block(task):
    seed, k, grid = task
    start = perf_counter()
    model = pilot_model(waveforms.geometry(seed, WINNER))
    setup = perf_counter()-start
    waveforms.check(model)
    result = []
    for db in grid:
        obs, labels = radio.transmit(model, 1, seed, k, db/100)
        start = perf_counter()
        counts, meta = run(obs)
        elapsed = perf_counter()-start
        row = dict(seed=seed, k=k, arm="one", db=db, setup=setup, seconds=elapsed, estimate=meta["estimate"],
                   calls=meta["calls"], action=sorted(counts.items()), final=radio.score(labels, counts))
        if meta.get("budget"):
            expected = int(np.clip(np.rint(radio.estimate(obs)[0]), 0, radio.MAX_K))
            assert meta["estimate"] == expected and meta["budget"] == min(radio.MAX_K, expected+6)
        verify(row)
        result.append(row)
    return result


def pilot(measure):
    from analysis import load, seeding, audit, means, paired_change
    grid, seeds = (220, 240), seeding("primary", 250)[:32]
    path = OUT/"pilot.jsonl"
    if measure:
        jobs = [(seed, 250, grid) for seed in seeds]
        with path.open("x") as stream, ProcessPoolExecutor(4, initializer=paired.fast_scl.install) as pool:
            for rows in pool.map(pilot_block, jobs):
                for row in rows:
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    with path.open() as f:
        table = audit(map(json.loads, f), {"one": grid}, dict.fromkeys(seeds, 250)) | load("primary")
    for db in grid:
        print("miss, false, severe %, bias, MAE, exact %, mean and p95 s")
        for name in (FINAL, "one"):
            a = means(seeds, table, name, [db])[:, 0]
            m = a.mean(0)
            print(db, name, np.round(np.r_[100*m[[0, 1, 4]], m[5:7], 100*m[7], m[11], np.quantile(a[:, 11], .95)], 4))
        paired_change(seeds, table, FINAL, "one", db)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tasks", nargs="+", choices=["train", "read", "pilot", "read-pilot", *CHECKS])
    for task in parser.parse_args().tasks:
        if task == "train":
            train()
            print("Learned slopes", fit(), flush=True)
        elif task in ("pilot", "read-pilot"):
            pilot(task == "pilot")
        elif task == "read":
            for panel in CHECKS:
                describe(panel)
        else:
            check(task)
            describe(task)
