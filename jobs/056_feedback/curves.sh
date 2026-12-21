#!/bin/bash
#PBS -N ura056
#PBS -l walltime=00:45:00
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -j oe
set -euo pipefail
job=jobs/056_feedback
out=results/dec56_feedback/cluster
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -n ${PBS_JOBID:-} && -n ${FEEDBACK56_STAGE:-} ]]; then
    cd "${PBS_O_WORKDIR%/$out/logs}"
    module load miniforge/3
    exec uv run --no-sync python "$job/cluster56.py" "$FEEDBACK56_STAGE" --release "${FEEDBACK56_CODE:?}" --index "${PBS_ARRAY_INDEX:-0}"
fi

[[ -f "$job/cluster56.py" && -f uv.lock ]] || { echo "Run from the checkout root" >&2; exit 1; }
case ${1:-plan} in
    plan|smoke|check|merge) exec uv run --no-sync python "$job/cluster56.py" "${1:-plan}" ;;
    submit) ;;
    *) echo "Usage: bash $0 [plan|smoke|submit|check|merge]" >&2; exit 2 ;;
esac
module load miniforge/3
manifest=$(uv run --no-sync python "$job/cluster56.py" manifest)
read -r count code <<< "$manifest"
[[ $count =~ ^[1-9][0-9]*$ && $code =~ ^[a-f0-9]{64}$ ]] || { echo "Invalid manifest" >&2; exit 2; }
opts="FEEDBACK56_CODE=$code"
if [[ -n ${UV_PROJECT_ENVIRONMENT:-} ]]; then
    [[ $UV_PROJECT_ENVIRONMENT = /* && $UV_PROJECT_ENVIRONMENT != *,* ]] || exit 2
    opts="$opts,UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
fi
script="$PWD/$job/curves.sh"
mkdir -p "$out/logs"
cd "$out/logs"
array=$(qsub -N ura056_curve -J "1-$count" -v "FEEDBACK56_STAGE=run,$opts" "$script")
echo "Confirmation array $array"
check=$(qsub -N ura056_check -W "depend=afterok:$array" -v "FEEDBACK56_STAGE=check,$opts" "$script")
echo "Decision check $check"
