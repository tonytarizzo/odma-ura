#!/bin/bash
# Run once on the login node from the repository root.
set -euo pipefail
job=jobs/045_polar_power
for script in run.py replay.py 045_replay.sh 045_scout.sh 045_power.sh 045_merge.sh; do
    [[ -f $job/$script ]] || { echo "Missing $job/$script in $PWD" >&2; exit 1; }
done
module load miniforge/3
uv sync --frozen
environment=()
if [[ -n ${UV_PROJECT_ENVIRONMENT:-} ]]; then
    [[ $UV_PROJECT_ENVIRONMENT = /* && $UV_PROJECT_ENVIRONMENT != *,* ]] || { echo "Expected an absolute environment path without a comma" >&2; exit 1; }
    environment=(-v "UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT")
fi
replay_id=$(qsub ${environment[@]+"${environment[@]}"} -J 1-16 "$job/045_replay.sh")
echo "Job 044 pilot replay $replay_id"
scout_id=$(qsub ${environment[@]+"${environment[@]}"} -W "depend=afterok:$replay_id" -J 1-12 "$job/045_scout.sh")
echo "Power comparison scout $scout_id"
array_id=$(qsub ${environment[@]+"${environment[@]}"} -W "depend=afterok:$scout_id" -J 1-256 "$job/045_power.sh")
echo "Power comparison array $array_id"
merge_id=$(qsub ${environment[@]+"${environment[@]}"} -W "depend=afterok:$array_id" "$job/045_merge.sh")
echo "Power comparison merge $merge_id"
