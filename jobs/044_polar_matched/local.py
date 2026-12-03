"""Resume the full design locally, synchronizing rounds before choosing the next grid."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from study import CONFIRM, SCOUT, OUT, plan, release, trial


if __name__ == "__main__":
    version = release()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for stage in range(5):
            energies = plan(stage, version)
            print(f"stage {stage}, hundredths of dB {energies}, release {version}", flush=True)
            if energies:
                for _ in pool.map(partial(trial, energies=energies, version=version), CONFIRM if stage == 4 else SCOUT):
                    pass
    import subprocess
    import sys
    from pathlib import Path
    subprocess.run([sys.executable, str(Path(__file__).with_name("analyze.py"))], check=True)
