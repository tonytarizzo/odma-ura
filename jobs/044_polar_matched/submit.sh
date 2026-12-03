#!/bin/bash
# Submit at the root of the isolated Job 044 source bundle.
set -euo pipefail
job=jobs/044_polar_matched/044_matched.sh
test -f "$job" && test -f jobs/044_polar_matched/analyze.py || { echo "Job 044 sources incomplete at $PWD" >&2; exit 1; }
case "${1:-}" in
    "") [[ $# == 0 ]] ;;
    --with-tin) [[ $# == 1 ]] ;;
    --tin-after) [[ $# == 3 ]] ;;
    --tin-complete) [[ $# == 2 ]] ;;
    *) echo "Usage: bash $0 [--with-tin | --tin-after PRIMARY_MERGE_ID PRIMARY_ROOT | --tin-complete PRIMARY_ROOT]" >&2; exit 2 ;;
esac
uv sync --frozen --check
environment=""
if [[ -n "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
    [[ "$UV_PROJECT_ENVIRONMENT" = /* ]] || { echo "Expected absolute UV_PROJECT_ENVIRONMENT" >&2; exit 1; }
    environment=",UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
fi
if [[ ${1:-} = --tin-* ]]; then
    origin=$(cd "${!#}" && pwd -P)
    [[ "$origin" != "$(pwd -P)" && -f "$origin/jobs/044_polar_matched/study.py" ]] || { echo "Expected separate primary root" >&2; exit 1; }
    dependency=()
    if [[ $1 = --tin-after ]]; then
        [[ $2 =~ ^[0-9]+(\.[[:alnum:]._-]+)?$ ]] || { echo "Expected PBS job ID of the scalar primary merge" >&2; exit 2; }
        dependency=(-W "depend=afterok:$2")
    else
        test -f "$origin/results/dec44_matched/analysis.json" || { echo "Primary merge has yet to finish" >&2; exit 1; }
    fi
    result=results/dec44_matched
    mkdir -p "$result"
    for part in scout confirm; do
        target="$origin/$result/$part"
        if [[ -e "$result/$part" || -L "$result/$part" ]]; then
            [[ $(readlink "$result/$part") = "$target" ]] || { echo "Existing $result/$part differs from primary" >&2; exit 1; }
        else
            ln -s "$target" "$result/$part"
        fi
    done
else
    for part in scout confirm; do
        [[ ! -L "results/dec44_matched/$part" ]] || { echo "Linked primary inputs belong to a separate study" >&2; exit 1; }
    done
    id=$(qsub -J 1-12 -N ura044_p0 -v "MATCH_STAGE=0$environment" "$job")
    echo "Scout 0 $id"
    for stage in 1 2 3; do
        id=$(qsub -W "depend=afterok:$id" -J 1-12 -N "ura044_p$stage" -v "MATCH_STAGE=$stage$environment" "$job")
        echo "Scout $stage $id"
    done
    id=$(qsub -W "depend=afterok:$id" -J 1-256 -N ura044_confirm -v "MATCH_STAGE=4$environment" "$job")
    echo "Confirmation $id"
    id=$(qsub -W "depend=afterok:$id" -N ura044_merge -v "MATCH_STAGE=merge$environment" "$job")
    echo "Analysis $id"
    [[ ${1:-} = --with-tin ]] || exit 0
    dependency=(-W "depend=afterok:$id")
fi
id=$(qsub ${dependency[@]+"${dependency[@]}"} -J 1-16 -N ura044_tinp -v "MATCH_STAGE=tin_pilot$environment" "$job")
echo "TIN scout replay $id"
id=$(qsub -W "depend=afterok:$id" -J 1-256 -N ura044_tinc -v "MATCH_STAGE=tin_confirm$environment" "$job")
echo "TIN gated confirmation $id"
id=$(qsub -W "depend=afterok:$id" -N ura044_tinmerge -v "MATCH_STAGE=tin_merge$environment" "$job")
echo "TIN analysis $id"
