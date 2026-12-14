"""Check the Job 044/045 load observations. Optional replay needs the 144 local Job 044 receipts."""

import argparse
from collections import Counter
import json
from math import erf, sqrt
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "jobs/044_polar_matched"))
import physical
import study
from framework.polar_repetition_scl import RepetitionPolarCode


def check_geometry():
    model = physical.geometry(1144100)
    assert len(model.groups) == 256 and model.groups[0].tolist() == [0]
    pos = model.positions
    assert pos[0, 0] == pos[148, 1] == 18
    print("Different generator rows:", len(model.groups), "constant sign at", model.groups[0])
    print("Resource 18 is constant for placement 0 and varies for placement 148.")
    energies = np.unique(model.pattern_energy)
    assert len(energies) == 3 and np.isclose(model.pattern_energy.mean(), 1)
    variance = 1 / (2 * model.B * 10**0.27)
    q = model.mean @ model.mean
    print("Mean signal energy at K250:", 250 + 250*249*q)
    print("SD of sum of packet energies:", sqrt(250 * model.pattern_energy.var()))
    class_sd = np.sqrt(variance * 256 / energies)
    print("Three slots, SD by class and total:", class_sd, np.linalg.norm(class_sd))
    g = energies.max() / 256
    data = (energies - g) / 255
    assert np.all(data > 0) and data.max() <= g and np.allclose(g + 255*data, energies)
    sd = sqrt(variance / g)
    print("One slot, SD, P(exact), P(within one):", sd, erf(.5 / (sd*sqrt(2))), erf(1.5 / (sd*sqrt(2))))
    print("Change in data chip energy (dB):", 10*np.log10(256*data/energies))


def check_summary():
    results = json.loads((ROOT / "results/dec45_power/analysis.json").read_text())
    for db in (240, 250, 270):
        r = results["energies"][str(db)]["three"]["transfer38"]
        w, m, h = r["missed_by_class"]
        assert w + m + h == r["totals"]["count_misses"] and r["sent_copies"] == 64000
        print(db/100, "dB, class misses, total, false copies, severe frames:", (w, m, h), w+m+h,
              r["totals"]["false_copies"], r["severe_frames"])


def subtract(model, y, counts):
    r = y.copy()
    for word, copies in counts.items():
        p, x = model.symbols(word)
        r[model.positions[p]] -= copies*x
    return r


def replay():
    scl = RepetitionPolarCode(86, 256, 16, 128)
    counts = Counter()
    errors = {250: [], 270: []}
    for seed in range(1144100, 1144244):
        model = physical.geometry(seed)
        assert np.array_equal(scl.information, model.code.information)
        assert len(model.groups) == 256 and model.groups[0].tolist() == [0]
        ids = dict(positions=study.digest(model.positions), amplitudes=study.digest(model.amplitudes),
                   information=study.digest(model.code.information))
        for db in errors:
            row = json.loads(study.path(seed, db).read_text())
            study.check(row, seed, db, row["release"])
            s, imag, words = physical.frame(model, seed, db/100)
            assert words == row["labels"] and row["hashes"] == dict(**ids, real=study.digest(s.y), imaginary=study.digest(imag))
            branch = row["arms"]["transfer38"]
            sent, action = Counter(words), Counter(dict(branch["action"]))
            missed = sent - action
            assert missed.total() == branch["metrics"]["count_misses"] and len(sent) == 250
            residual, noise = subtract(model, s.y, action), subtract(model, s.y, sent)
            q, raw = model.mean @ model.mean, s.y @ s.y - model.n*s.noise_var
            estimate = 2*raw / (1-q + sqrt((1-q)**2 + 4*q*raw))
            errors[db].append(estimate - 250)
            for word in missed:
                p, x = model.symbols(word)
                at = model.positions[p]
                # Both probes use thermal scaling. The residual probe is deliberately mismatched.
                hits = []
                for local in (residual[at], noise[at] + x):
                    candidates, _ = scl.decode_list(2*model.amplitudes[p]*local/s.noise_var)
                    hits.append(bool(len(candidates) and model.word(p, candidates[0]) == word))
                counts[db, p < row["groups"][0], *hits] += 1
    for db, diff in errors.items():
        print(db/100, "dB, initial energy estimate RMSE:", np.sqrt(np.mean(np.square(diff))))
        for weak in (True, False):
            table = np.array([[counts[db, weak, a, b] for b in (False, True)] for a in (False, True)])
            print("Weak only" if weak else "Other classes", "rows residual miss/hit, columns isolated miss/hit")
            print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Recreate the two oracle probes on 144 saved Job 044 frames")
    args = parser.parse_args()
    check_geometry()
    check_summary()
    if args.replay:
        replay()
