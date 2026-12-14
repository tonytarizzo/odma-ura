"""Plain delayed list widening/SIC and a paired count readout on exactly the IDs it sees."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from rollback_frames import Work, geometry, make_frame, native
from baselines.polar import PolarCode
from rollback_rescue import count_action, polar_list, prepare


def hard_rescue(s, accepted):
    start = time.perf_counter()
    model, decoded = s.model, set(accepted)
    residual = s.y.copy()
    for w in accepted:
        p, values = model.symbols(w)
        residual[model.positions[p]] -= values
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, 512)
    pool, queried, calls = set(), set(), 0
    for _ in range(4):
        remaining = s.k-len(decoded)
        if not remaining:
            break
        ordered = Work(model).patterns(residual, len(queried)+8)
        current = []
        for p in [int(p) for p in ordered if p not in queried][:8]:
            queried.add(p)
            ids = polar_list(model, code, p, residual, s.noise_var+(remaining-1)/model.n)
            calls += 1
            pool.update(ids)
            if ids and ids[0] not in decoded:
                current.append(ids[0])
                decoded.add(ids[0])
                if len(decoded) == s.k:
                    break
        if current:
            queried.clear()
        for w in current:
            p, values = model.symbols(w)
            residual[model.positions[p]] -= values
    return Counter(decoded), pool, calls, time.perf_counter()-start


def run(scenario, *, count_readout=False):
    accepted, base = native(scenario)
    action, pool, calls, seconds = hard_rescue(scenario, accepted)
    if count_readout:
        action, _ = count_action(scenario, prepare(scenario, accepted), base["valid_ids"], pool)
    return dict(action), {"native":base, "extra_calls":calls, "discovery_seconds":seconds}


def main(out, seed):
    records = [json.loads(line) for line in (out/f"native_{seed}.jsonl").read_text().splitlines()]
    assert len(records)==16
    model, _ = geometry(seed)
    with (out/f"hard_{seed}.jsonl").open("x") as handle:
        for row in records:
            s, labels = make_frame(model,seed,row["frame"])
            assert labels == row["truth"] and hashlib.sha256(s.y.tobytes()).hexdigest()==row["y_sha256"]
            hard, pool, calls, seconds = hard_rescue(s, row["accepted"])
            start = time.perf_counter()
            counted, _ = count_action(s,prepare(s,row["accepted"]),row["valid_ids"],pool)
            extra = time.perf_counter()-start
            truth=Counter(labels)
            result=dict(seed=seed, frame=row["frame"], y_sha256=row["y_sha256"], calls=calls, extra_seconds=seconds,
                        readout_seconds=extra, hard_misses=s.k-(hard&truth).total(), count_misses=s.k-(counted&truth).total(),
                        hard_false=(hard-truth).total(), count_false=(counted-truth).total(),
                        hard=sorted(hard.items()), counted=sorted(counted.items()), native_seconds=row["seconds"])
            handle.write(json.dumps(result)+"\n")
            handle.flush()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    main(args.out,args.seed)
