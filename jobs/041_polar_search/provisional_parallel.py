"""Execute a disjoint seed slice of the frozen common-prefix study; the original driver verifies the full cohort."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import provisional_rate_fresh as fresh
from provisional_rate_trial import SEEDS
from provisional_shared import receipt, save
from provisional_trial import count_growth, hp


def run(root, panel, start, end):
    reference = root / "confirmation"
    source = json.loads((reference / "freeze.json").read_bytes())
    job = Path(__file__).parent
    assert source["sources"] == {name: hp(job / name) for name in source["sources"]}
    out = root / panel
    out.mkdir(exist_ok=True, parents=True)
    side = out / "prefix_receipts"
    side.mkdir(exist_ok=True)
    seeds = SEEDS[panel]
    if not seeds[0] <= start <= end <= seeds[-1]:
        raise ValueError("Slice outside frozen cohort")
    freeze = {**source, "seeds": list(seeds)}
    if not (out / "freeze.json").exists():
        save(out / "freeze.json", freeze)
    assert json.loads((out / "freeze.json").read_bytes()) == freeze
    release = dict(source=hp(job / "provisional_shared.py"), prior=hp(out / "freeze.json"),
                   design=hp(job / "provisional_shared_design.md"))
    if not (side / "freeze.json").exists():
        save(side / "freeze.json", release)
    assert json.loads((side / "freeze.json").read_bytes()) == release
    for seed in range(start, end+1):
        record = out / f"frame_{seed}.json"
        companion = side / record.name
        if companion.exists():
            assert json.loads(companion.read_bytes())["record_sha256"] == hp(record)
            continue
        if record.exists():
            raise RuntimeError(f"Concurrent or partially written frame {seed}")
        captured = []

        def observe(scenario):
            snapshot = count_growth(scenario)
            captured.append(snapshot)
            return snapshot

        with patch.object(fresh, "count_growth", observe):
            row = fresh.cold(seed)
        assert len(captured) == 1
        save(record, row)
        base, meta = captured[0]
        save(companion, receipt(seed, base, meta, record))
        if (seed - start + 1) % 8 == 0:
            print(panel, seed, "physical receipt complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel", choices=tuple(SEEDS))
    p.add_argument("start", type=int)
    p.add_argument("end", type=int)
    args = p.parse_args()
    run(args.root, args.panel, args.start, args.end)
