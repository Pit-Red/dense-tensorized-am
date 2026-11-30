#!/bin/bash
# One worker per array task. Submitted by
# cluster/slurm/submit.sh, which sets --array, --cpus-per-task,
# --mem-per-cpu, --time and exports DTAM_CONFIG, DTAM_STOP_AFTER.
#SBATCH --job-name=dtam-work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source cluster/slurm/env.sh
pin_threads
run_py -m src.cluster work "$DTAM_CONFIG" --stop-after "$DTAM_STOP_AFTER"
