#!/bin/bash
#PBS -N ura045_power
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=1:mem=12gb
#PBS -j oe
set -euo pipefail
cd "${PBS_O_WORKDIR:?Submit from the repository root}"
stage=${1:-shard}
case $stage in
    replay) limit=16 ;;
    scout) limit=12 ;;
    shard) limit=256 ;;
    merge) limit=0 ;;
    *) echo "Unknown Job 045 stage $stage" >&2; exit 2 ;;
esac
args=("$stage")
if (( limit )); then
    idx=${PBS_ARRAY_INDEX:?Expected a PBS array index}
    [[ $idx =~ ^[1-9][0-9]{0,2}$ && $idx -le $limit ]] || { echo "Invalid $stage index $idx" >&2; exit 2; }
    args+=("$idx")
fi
module load miniforge/3
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/dec45_power/logs
exec >> "results/dec45_power/logs/${PBS_JOBID:?}.$stage${idx:+.$idx}.log" 2>&1
if [[ $stage == replay ]]; then
    exec uv run --no-sync python jobs/045_polar_power/replay.py "$idx"
fi
exec uv run --no-sync python jobs/045_polar_power/run.py "${args[@]}"
