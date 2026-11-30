#!/bin/bash
# Whole nodes: one worker per srun task, DTAM_NODE_CORES / cpus-per-task of
# them per node, all pulling from the same queue. Submitted by
# cluster/slurm/submit.sh --nodes N, which sets --partition, --nodes,
# --ntasks-per-node, --cpus-per-task, --time and exports DTAM_CONFIG,
# DTAM_STOP_AFTER.
#SBATCH --job-name=dtam-node
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source cluster/slurm/env.sh
# srun no longer inherits --cpus-per-task from sbatch (Slurm >= 22.05).
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
# A worker that exits early (nothing left for it) must not end the others.
srun --kill-on-bad-exit=0 --cpu-bind=cores bash -c '
    source cluster/slurm/env.sh
    pin_threads
    run_py -m src.cluster work "$DTAM_CONFIG" --stop-after "$DTAM_STOP_AFTER"
'
