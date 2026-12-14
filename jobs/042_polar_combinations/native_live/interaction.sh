#!/bin/bash
#PBS -N ura042_components
#PBS -J 1-48
#PBS -l walltime=03:00:00
#PBS -l select=1:ncpus=2:mem=8gb
#PBS -j oe
set -euo pipefail
cd "${PBS_O_WORKDIR:?Submit from repository root}"
module load miniforge/3
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/dec42_native_interaction_hpc/logs
exec > "results/dec42_native_interaction_hpc/logs/${PBS_JOBID:?}.${PBS_ARRAY_INDEX:?}.log" 2>&1
uv run --no-sync python jobs/042_polar_combinations/native_live/interaction.py --shard "$PBS_ARRAY_INDEX"
