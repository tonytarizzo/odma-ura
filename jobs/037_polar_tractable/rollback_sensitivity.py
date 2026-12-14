"""Two prespecified transfer checks for the primary rollback experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_rollback import audit_frame
from rollback_frames import ODMAPolarBaseline, PolarModel, PolarScenario, balanced_energy, integer, native
from baselines.polar import PolarCode


def main(out, seed, k, db, frames):
    bp = {50: 12, 100: 13}[k]
    block = ODMAPolarBaseline(100, 30000, seed, prefix_bits=bp, code_length=512, crc_bits=16, list_size=128)
    energy, balance = balanced_energy(block.positions, block.n)
    model = PolarModel(block.polar, block.positions, np.sqrt(energy), block.n)
    wider = PolarCode(model.b, 512, 16, 512)
    variance = 1. / (200 * 10**(db/10))
    with (out / f"transfer_K{k}_s{seed}.jsonl").open("x") as handle:
        for frame in range(frames):
            rng = np.random.default_rng([841136, k, seed, frame])
            labels = [integer(row) for row in rng.integers(2, size=(k, 100), dtype=np.uint8)]
            noise = rng.normal(0., np.sqrt(variance), model.n)
            y = noise.copy()
            for w in labels:
                p, values = model.symbols(w)
                y[model.positions[p]] += values
            s = PolarScenario(model, y, k, variance)
            accepted, baseline = native(s)
            row = dict(seed=seed, frame=frame, truth=labels, accepted=list(accepted),
                       y_sha256=hashlib.sha256(y.tobytes()).hexdigest(), **baseline)
            result = audit_frame(s, labels, row)
            result.update(k=k, ebn0_db=db, balance=balance)
            for miss in result["oracle"]["missing"]:
                w = miss["word"]
                p, values = model.symbols(w)
                llr = 2 * model.amplitudes[p] * (noise[model.positions[p]] + values) / variance
                payloads, _ = wider.decode_list(llr)
                miss["isolated_wide"] = any(model.word(p, v) == w for v in payloads)
            handle.write(json.dumps(result) + "\n")
            handle.flush()
    print(seed, k, frames, "transfer frames complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k", type=int, choices=(50,100), required=True)
    parser.add_argument("--db", type=float, required=True)
    parser.add_argument("--frames", type=int, default=8)
    args = parser.parse_args()
    main(args.out, args.seed, args.k, args.db, args.frames)
