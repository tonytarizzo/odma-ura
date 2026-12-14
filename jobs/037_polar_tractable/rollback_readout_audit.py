"""Replace only retained-state tail allocation by multiset MAP in the stalled-batch receiver."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import rollback_rescue
from rollback_frames import geometry, make_frame
from rollback_progressive import progressive


def main(out, seed):
    model, _ = geometry(seed)
    rows = [json.loads(l) for l in (out/f"progressive_{seed}.jsonl").read_text().splitlines()]
    native_rows = [json.loads(l) for l in (out/f"native_{seed}.jsonl").read_text().splitlines()]
    assert len(rows) == len(native_rows) == 16
    with (out/f"map_audit_{seed}.jsonl").open("x") as handle:
        for row, native in zip(rows, native_rows):
            s, labels = make_frame(model,seed,row["frame"])
            accepted, valid = native["accepted"], native["valid_ids"]
            prep = rollback_rescue.prepare(s, accepted)
            arm = row["arms"]["ungated"]
            common, gaps, states, changed = set(), [], [], []
            def map_only(configurations, weights, h):
                best = int(np.argmax(weights))
                gaps.append(float(weights[best]))
                return dict(Counter(configurations[best])), []
            for b in arm["batches"]:
                common.update(b["new_ids"])
                tails, meta = rollback_rescue.count_action(s,prep,valid,common)
                with patch.object(rollback_rescue, "sparse_readout", map_only):
                    selected, _ = rollback_rescue.count_action(s,prep,valid,common)
                changed.append(selected != tails)
                states.append(meta["states"])
            if sorted(tails.items()) != [tuple(x) for x in arm["output"]]:
                raise RuntimeError("Frozen tail action did not replay")
            if any(changed):
                # A changed intermediate action can produce a different list. Run that full alternative on its own residuals.
                with patch.object(rollback_rescue, "sparse_readout", map_only):
                    action, _, _, _ = progressive(s,accepted,valid,"ungated")
            else:
                action = tails
            result = dict(seed=seed, frame=row["frame"], conditional_states=states, differs_on_frozen_batches=changed,
                          tail_action_misses=arm["misses"], map_action_misses=s.k-(action & Counter(labels)).total(),
                          final_action_differs=action!=tails, minimum_dominant_weight=min(gaps) if gaps else None)
            handle.write(json.dumps(result)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    main(args.out,args.seed)
