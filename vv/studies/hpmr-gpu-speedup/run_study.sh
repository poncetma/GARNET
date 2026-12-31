#!/usr/bin/env bash
# One case of cases.txt, for a Slurm array: run_study.sh cpu|gpu PYTHON
# The array index counts the cases of that device from 0. CPU cases need a node
# of their own (sbatch --exclusive): they are single-threaded but limited by the
# memory bandwidth, and slow each other down on a shared node.
set -euo pipefail
device=$1
python=$2
cd "$(dirname "$0")"
line=$(grep "^$device " cases.txt | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$line" ] || { echo "no $device case $SLURM_ARRAY_TASK_ID" >&2; exit 2; }
read -r _ method refine layers repeats options <<< "$line"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$line, on $(hostname), $(date -Is)"
# options unquoted on purpose: several words
exec "$python" -u run_cases.py "$method" "$refine" "$layers" "$device" --repeats "$repeats" --verbose $options
