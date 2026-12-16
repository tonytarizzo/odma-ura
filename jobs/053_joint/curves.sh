#!/bin/bash
#PBS -N ura053
#PBS -l walltime=01:00:00
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -j oe
set -euo pipefail
job=jobs/053_joint
out=results/dec53_joint/cluster
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ -n ${PBS_JOBID:-} && -n ${LOAD53_STAGE:-} ]]; then
    cd "${PBS_O_WORKDIR%/$out/logs}"
    module load miniforge/3
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-${PBS_JOBID}"
    exec uv run --no-sync python "$job/load53.py" "$LOAD53_STAGE" --release "${LOAD53_CODE:?}" --index "${PBS_ARRAY_INDEX:-0}"
fi

[[ -f "$job/load53.py" && -f uv.lock ]] || { echo "Run from the checkout root" >&2; exit 1; }
stage=${1:-plan}
case $stage in
    plan|bundle|smoke|merge|extended) exec uv run --frozen python "$job/load53.py" "$stage" ;;
    submit|extend) ;;
    *) echo "Usage: bash $0 [plan|bundle|smoke|submit [051_POST_ID]|merge|extend|extended]" >&2; exit 2 ;;
esac
module load miniforge/3
uv sync --frozen
dep=""
if [[ $stage = submit ]]; then
    flags=()
    if [[ -n ${2:-} ]]; then
        [[ $2 =~ ^[0-9]+([.][a-zA-Z0-9.-]+)?$ ]] || { echo "Use the single 051 post-job ID" >&2; exit 2; }
        flags=(--waiting)
        dep=":$2"
    fi
    manifest=$(uv run --no-sync python "$job/load53.py" manifest "${flags[@]}")
    read -r scouts count code <<< "$manifest"
    [[ $scouts =~ ^[1-9][0-9]*$ ]] || exit 2
else
    manifest=$(uv run --no-sync python "$job/load53.py" edges)
    read -r count code <<< "$manifest"
    if [[ $count = 0 ]]; then echo "No open endpoints to extend."; exit 0; fi
fi
[[ $count =~ ^[1-9][0-9]*$ && $code =~ ^[a-f0-9]{64}$ ]] || { echo "Invalid manifest" >&2; exit 2; }
opts="LOAD53_CODE=$code"
if [[ -n ${UV_PROJECT_ENVIRONMENT:-} ]]; then
    [[ $UV_PROJECT_ENVIRONMENT = /* && $UV_PROJECT_ENVIRONMENT != *,* ]] || exit 2
    opts="$opts,UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
fi
script="$PWD/$job/curves.sh"
mkdir -p "$out/logs"
cd "$out/logs"
if [[ $stage = submit ]]; then
    pilot=$(qsub -N ura053_scout -J "1-$scouts" -v "LOAD53_STAGE=scout,$opts" "$script")
    echo "Energy scouts $pilot"
    array=$(qsub -N ura053_curve -J "1-$count" -W "depend=afterok:$pilot$dep" -v "LOAD53_STAGE=confirm,$opts" "$script")
    post=merge
else
    array=$(qsub -N ura053_edge -J "1-$count" -v "LOAD53_STAGE=edge,$opts" "$script")
    post=extended
fi
echo "Paired array $array"
merge=$(qsub -N ura053_post -W "depend=afterok:$array" -v "LOAD53_STAGE=$post,$opts" "$script")
echo "Analysis $merge"
