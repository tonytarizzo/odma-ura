"""Independent confirmation of the selected stalled-batch rollback policy against progressive SCL512."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from rollback_frames import geometry, make_frame, native
from rollback_progressive import progressive


def main(out, seed, frames):
    model, balance = geometry(seed)
    with (out / f"replication_{seed}.jsonl").open("x") as handle:
        for frame in range(frames):
            s, labels = make_frame(model, seed, frame)
            accepted, base = native(s)
            truth, native_action, valid = Counter(labels), Counter(accepted.keys()), set(base["valid_ids"])
            row = dict(seed=seed, frame=frame, y_sha256=hashlib.sha256(s.y.tobytes()).hexdigest(), balance=balance,
                       native_misses=s.k-(truth & native_action).total(), native_false=(native_action-truth).total(),
                       native_calls=base["calls"], native_seconds=base["seconds"], native_output=sorted(native_action.items()),
                       native_valid_ids=base["valid_ids"], truth=labels, arms={})
            modes = ("progressive","ungated") if frame%2 == 0 else ("ungated","progressive")
            for mode in modes:
                action, pool, batches, seconds = progressive(s, list(accepted), base["valid_ids"], mode)
                hit = (truth & action).total()
                row["arms"][mode] = dict(misses=s.k-hit, false_copies=action.total()-hit, output=sorted(action.items()),
                    coverage=sum(n for w,n in truth.items() if w in pool|valid), new_false_ids=len(pool-valid-truth.keys()),
                    new_correct=sorted((pool-valid) & truth.keys()), extra_seconds=seconds, batches=batches)
            handle.write(json.dumps(row)+"\n")
            handle.flush()
    print(seed, frames, "replication frames complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    main(args.out, args.seed, args.frames)
