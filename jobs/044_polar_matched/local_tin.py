"""Follow the original local confirmation, adding the gated overlap-variance control on each completed seed."""
import os
import time

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import json

import study
import tin_control
import tin_threshold


def main():
    versions = tin_control.version()
    if not tin_threshold.passed(versions):
        raise RuntimeError("Pilot did not pass the declared advancement gate")
    # Queue behind the already running coordinator. A paired source row is published by atomic link.
    while not (study.OUT / "confirm").exists():
        time.sleep(30)
    energies = study.plan(4, versions["receiver_release"])
    for seed in study.CONFIRM:
        while not all(study.path(seed, db).is_file() for db in energies):
            time.sleep(30)
        tin_threshold.trial(seed, energies, versions)
        print(f"checked supplement {seed}", flush=True)
    result = tin_threshold.merge(energies, versions)
    target = tin_threshold.OUT / "analysis.json"
    if target.exists():
        if json.loads(target.read_text()) != json.loads(json.dumps(result)):
            raise ValueError("Supplement merge differs from existing result")
    else:
        study.save(target, result)


if __name__ == "__main__":
    main()
