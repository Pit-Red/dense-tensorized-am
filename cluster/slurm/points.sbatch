#!/bin/bash
# One python module call per array task. From the repository root:
#
#   sbatch --array=0-N -c 16 --mem-per-cpu=2G \
#       -t 04:00:00 --export=ALL,DTAM_MODULE=src.generative.landscape_shift,\
#   DTAM_ARGS="ARGS OF TASK 0;ARGS OF TASK 1;..." cluster/slurm/points.sbatch
#
# DTAM_ARGS separates the tasks' argument strings by ";"; task i takes the
# i-th, split on spaces.
#SBATCH --job-name=dtam-points
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source cluster/slurm/env.sh
pin_threads
IFS=';' read -r -a TASKS <<< "$DTAM_ARGS"
read -r -a ARGS <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $DTAM_MODULE ${ARGS[*]}"
run_py -m "$DTAM_MODULE" "${ARGS[@]}"
