#!/bin/bash
# points.sbatch packed onto a whole node: the tasks of DTAM_ARGS (";"-separated
# argument strings for DTAM_MODULE) run DTAM_PARALLEL at a time, each with
# DTAM_NODE_CORES / DTAM_PARALLEL BLAS threads. For when the per-user array
# submit limit is full. From the repository root:
#
#   sbatch --partition=$DTAM_NODE_PARTITION --nodes=1 -t 06:00:00 \
#       --export=ALL,DTAM_MODULE=...,DTAM_PARALLEL=8,DTAM_ARGS="...;..." \
#       cluster/slurm/points_node.sbatch
#SBATCH --job-name=dtam-points-node
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source cluster/slurm/env.sh
PARALLEL="${DTAM_PARALLEL:-8}"
THREADS=$(( DTAM_NODE_CORES / PARALLEL ))
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS
export -f run_py
export DTAM_RUNTIME DTAM_SIF DTAM_VENV DTAM_BIND DTAM_MODULE
# One line per task; each runs as its own process, its log tagged by index.
tr ';' '\n' <<< "$DTAM_ARGS" | nl -v0 -w1 -s' ' |
    xargs -P "$PARALLEL" -L 1 bash -c \
        'i=$0; echo "task $i: $DTAM_MODULE $*";
         run_py -m "$DTAM_MODULE" "$@" > "logs/dtam-points-node-$SLURM_JOB_ID-$i.out" 2>&1 \
             && echo "task $i done" || echo "task $i FAILED"'
