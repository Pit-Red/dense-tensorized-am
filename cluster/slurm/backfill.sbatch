#!/bin/bash
# One back-fill task per array index: writes the missing MPS
# checkpoints of its share of the selected groups (src.generative.checkpoint).
# Submitted by cluster/slurm/backfill.sh, which sets --array,
# --mem-per-cpu, --time and exports DTAM_CONFIG, DTAM_SELECT.
#SBATCH --job-name=dtam-backfill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source cluster/slurm/env.sh
pin_threads
# DTAM_SELECT is a list of options (e.g. "--n-patterns 8000 --chi-maxs 200"):
# split on spaces on purpose.
# shellcheck disable=SC2086
run_py -m src.generative.checkpoint "$DTAM_CONFIG" $DTAM_SELECT \
    --task "$SLURM_ARRAY_TASK_ID" --tasks "$SLURM_ARRAY_TASK_COUNT"
