#!/bin/bash
#PBS -l walltime=08:00:00
#PBS -l select=1:ncpus=2:mem=16gb
#PBS -N ura037_terminal
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:?Submit from the extracted odma-terminal-037 directory}"
module load miniforge/3
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export UV_NO_SYNC=1
mkdir terminal_confirmation_return
exec > terminal_confirmation_return/job.log 2>&1
printf 'PBS job %s\n' "${PBS_JOBID:?}"
uv --version
uv run --no-sync python jobs/037_polar_tractable/package_terminal_confirmation.py --check
uv run --no-sync python - <<'PY'
import json, os, platform, sys
import numpy, scipy, torch
print(json.dumps(dict(python=sys.version, platform=platform.platform(), machine=platform.machine(), numpy=numpy.__version__,
    scipy=scipy.__version__, torch=torch.__version__, pbs_job=os.environ['PBS_JOBID'],
    threads={name:os.environ[name] for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')})))
numpy.show_config()
PY
uv run --no-sync python jobs/037_polar_tractable/diagnose_terminal_confirmation.py --out terminal_confirmation_return/main
