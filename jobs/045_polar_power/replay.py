"""Recreate the Job 044 design inputs for Job 045 from the source checkout."""
from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
run = import_module("jobs.045_polar_power.run")

# Union of energies actually measured in the four original adaptive scout stages, in hundredths of a dB.
SCOUT_ENERGIES = (170, 220, 245, 270, 370, 470, 520, 570)


def replay(index):
    if not 1 <= index <= len(run.tin_control.SEEDS):
        raise ValueError("Expected a one-based Job 044 pilot index from 1 to 16")
    versions = run.tin_control.version()
    if index <= len(run.study.SCOUT):
        run.study.trial(run.study.SCOUT[index - 1], SCOUT_ENERGIES, versions['receiver_release'])
    run.tin_control.trial(run.tin_control.SEEDS[index - 1], versions)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    replay(parser.parse_args().index)
