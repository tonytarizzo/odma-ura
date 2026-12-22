#!/bin/bash
#PBS -N ura058
#PBS -l walltime=02:00:00
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -j oe
set -euo pipefail
job=jobs/058_capacity
out=results/dec58_capacity/cluster
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -n ${PBS_JOBID:-} && -n ${CAPACITY58_STAGE:-} ]]; then
    cd "${PBS_O_WORKDIR%/$out/logs}"
    module load miniforge/3
    exec uv run --no-sync python "$job/cluster58.py" "$CAPACITY58_STAGE" --release "${CAPACITY58_CODE:?}" --index "${PBS_ARRAY_INDEX:-0}"
fi

[[ -f "$job/cluster58.py" && -f uv.lock ]] || { echo "Run from the checkout root" >&2; exit 1; }
case ${1:-plan} in
    plan|smoke|check|audit|merge) exec uv run --no-sync python "$job/cluster58.py" "${1:-plan}" ;;
    submit) ;;
    *) echo "Usage: bash $0 [plan|smoke|submit|check|audit|merge]" >&2; exit 2 ;;
esac
module load miniforge/3
manifest=$(uv run --no-sync python "$job/cluster58.py" manifest)
read -r count code <<< "$manifest"
[[ $count =~ ^[1-9][0-9]*$ && $code =~ ^[a-f0-9]{64}$ ]] || { echo "Invalid manifest" >&2; exit 2; }
opts="CAPACITY58_CODE=$code"
if [[ -n ${UV_PROJECT_ENVIRONMENT:-} ]]; then
    [[ $UV_PROJECT_ENVIRONMENT = /* && $UV_PROJECT_ENVIRONMENT != *,* ]] || exit 2
    opts="$opts,UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
fi
script="$PWD/$job/curves.sh"
mkdir -p "$out/logs"
cd "$out/logs"
array=$(qsub -N ura058_curve -J "1-$count" -v "CAPACITY58_STAGE=run,$opts" "$script")
echo "Confirmation array $array"
check=$(qsub -N ura058_check -W "depend=afterok:$array" -v "CAPACITY58_STAGE=check,$opts" "$script")
echo "Decision check $check"
