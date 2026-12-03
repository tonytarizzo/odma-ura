#!/bin/bash
#PBS -N ura044_match
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -j oe
set -euo pipefail
cd "${PBS_O_WORKDIR:?Submit from the extracted project root}"
module load miniforge/3
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/dec44_matched/logs
exec > "results/dec44_matched/logs/${PBS_JOBID:?}.${PBS_ARRAY_INDEX:-merge}.log" 2>&1
job=jobs/044_polar_matched
case "${MATCH_STAGE:?Submit through submit.sh}" in
    0|1|2|3|4) uv run --no-sync python "$job/study.py" "$MATCH_STAGE" "${PBS_ARRAY_INDEX:?}" ;;
    merge) uv run --no-sync python "$job/analyze.py" ;;
    tin_pilot|tin_confirm) uv run --no-sync python "$job/tin_threshold.py" "${MATCH_STAGE#tin_}" "${PBS_ARRAY_INDEX:?}" ;;
    tin_merge) uv run --no-sync python "$job/tin_threshold.py" merge ;;
    *) echo "Invalid MATCH_STAGE=$MATCH_STAGE" >&2; exit 2 ;;
esac
