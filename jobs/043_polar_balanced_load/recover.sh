#!/bin/bash
#PBS -N ura043_repair
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=1:mem=12gb
#PBS -j oe
set -euo pipefail
if [[ ${1:-} == submit ]]; then
    script=jobs/043_polar_balanced_load/recover.sh
    test -f "$script"
    id=$(qsub -J 1-16 -v LOAD_PHASE=pilot,LOAD_ROUND=0 "$script")
    echo "Pilot 0 $id"
    for round in 1 2 3; do
        id=$(qsub -W "depend=afterok:$id" -J 1-16 -v "LOAD_PHASE=pilot,LOAD_ROUND=$round" "$script")
        echo "Pilot $round $id"
    done
    id=$(qsub -W "depend=afterok:$id" -J 1-256 -v LOAD_PHASE=confirm "$script")
    echo "Confirmation $id"
    qsub -W "depend=afterok:$id" -v LOAD_PHASE=merge "$script"
    exit
fi
cd "${PBS_O_WORKDIR:?Submit from the repository root}"
module load miniforge/3
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=results/dec43_variance_recovery/logs
mkdir -p "$out"
exec > "$out/${PBS_JOBID:?}.${PBS_ARRAY_INDEX:-merge}.log" 2>&1
args=("${LOAD_PHASE:?}")
if [[ $LOAD_PHASE != merge ]]; then args+=(--shard "${PBS_ARRAY_INDEX:?}"); fi
if [[ $LOAD_PHASE == pilot ]]; then args+=(--round "${LOAD_ROUND:?}"); fi
exec uv run --no-sync python jobs/043_polar_balanced_load/recover_loads.py "${args[@]}"
