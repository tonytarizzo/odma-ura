"""Finish the frozen cold readback with the same representation for live and persisted count pairs."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import provisional_rate_fresh as fresh
from provisional_rate_trial import SEEDS
from provisional_shared import save
from provisional_trial import hp


def verify(root):
    job = Path(__file__).parent
    original = fresh.run

    def json_pairs(*args, **kwargs):
        counts, meta = original(*args, **kwargs)
        trace = meta["challenge"]
        if "fit" in trace:
            # The original audit compares live tuples with lists deserialized from JSON.
            pairs = trace["fit"]
            encoded = [list(pair) for pair in pairs]
            assert [tuple(pair) for pair in encoded] == pairs
            trace = {**trace, "fit": encoded}
        return counts, {**meta, "challenge": trace}

    for panel in ("confirmation", "replication"):
        out = root / panel
        freeze = json.loads((out / "freeze.json").read_bytes())
        seeds = SEEDS[panel]
        assert freeze["seeds"] == list(seeds) and freeze["sources"] == {p: hp(job/p) for p in freeze["sources"]}
        receipts = out / "prefix_receipts"
        release = json.loads((receipts / "freeze.json").read_bytes())
        assert release == dict(source=hp(job/"provisional_shared.py"), prior=hp(out/"freeze.json"),
                               design=hp(job/"provisional_shared_design.md"))
        for seed in seeds:
            name = f"frame_{seed}.json"
            while not (receipts / name).exists():
                time.sleep(2)
            info = json.loads((receipts / name).read_bytes())
            assert info["record_sha256"] == hp(out/name) and info["seed"] == seed and info["meta"]["complete"]
        with patch.object(fresh, "run", json_pairs):
            result = fresh.audit(out, seeds)
        result["verification_adapter_sha256"] = hp(Path(__file__))
        save(out / "summary.json", result)
        print(panel, "verified", result["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
