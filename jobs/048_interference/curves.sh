#!/bin/bash
#PBS -N ura048
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -j oe
# Run from the checkout or extracted bundle root. Only "submit" calls qsub.
set -euo pipefail
job=jobs/048_interference
out=results/dec48_interference/cluster

# Append one selected name here after a research stage. The array and analysis share this list.
arms=(known dec6 dec12 dec24 regions guard joint oz rescue adapted redesign wide cascade power14)

if [[ -n ${PBS_JOBID:-} && -n ${CURVE_STAGE:-} ]]; then
    # qsub runs in the log directory to keep scheduler output out of the checkout root.
    cd "${PBS_O_WORKDIR%/$out/logs}"
    case $CURVE_STAGE in
        worker) index=${PBS_ARRAY_INDEX:?Expected an array index} ;;
        merge) index=0 ;;
        *) echo "Invalid curve stage" >&2; exit 2 ;;
    esac
    module load miniforge/3
    export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    exec uv run --no-sync python "$job/curves.py" "$CURVE_STAGE" --index "$index" --release "${CURVE_RELEASE:?}" --arms "${arms[@]}"
fi

[[ -f "$job/curves.py" && -f uv.lock ]] || { echo "Run from the repository or bundle root" >&2; exit 1; }
case ${1:-plan} in
    plan|bundle|smoke)
        exec uv run --frozen python "$job/curves.py" "${1:-plan}" --arms "${arms[@]}" ;;
    submit) ;;
    *) echo "Usage: bash $0 [plan|bundle|smoke|submit]" >&2; exit 2 ;;
esac
module load miniforge/3
uv sync --frozen
manifest=$(uv run --no-sync python "$job/curves.py" manifest --arms "${arms[@]}")
read -r count release <<< "$manifest"
[[ $count =~ ^[1-9][0-9]*$ && $release =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid curve manifest" >&2; exit 1; }
opts="CURVE_RELEASE=$release"
if [[ -n ${UV_PROJECT_ENVIRONMENT:-} ]]; then
    [[ $UV_PROJECT_ENVIRONMENT = /* && $UV_PROJECT_ENVIRONMENT != *,* ]] || { echo "Expected absolute environment path without a comma" >&2; exit 1; }
    opts="$opts,UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
fi
script="$PWD/$job/curves.sh"
mkdir -p "$out/logs"
cd "$out/logs"
array=$(qsub -J "1-$count" -v "CURVE_STAGE=worker,$opts" "$script")
echo "Paired curve array $array"
merge=$(qsub -N ura048_merge -W "depend=afterok:$array" -v "CURVE_STAGE=merge,$opts" "$script")
echo "Curve analysis $merge"
