#!/bin/bash
# Energy distributions of one point per array task (src.generative.energies):
# rebuilds the point's model and writes stored / held-out / noise /
# generated free energies to results/energies/. From the repository root:
#
#   sbatch --array=0-1 -c 16 --mem-per-cpu=2G \
#       -t 04:00:00 --export=ALL,DTAM_POINTS="CFG|BETA|K|CHI|CUT|SEED;..." \
#       cluster/slurm/energies.sbatch
#
# DTAM_POINTS lists the points separated by ";", fields by "|"; task i takes
# the i-th. Memory: ~26 GB at K = 8000, chi 400; ~100 GB at chi 800.
#SBATCH --job-name=dtam-energies
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source cluster/slurm/env.sh
pin_threads
IFS=';' read -r -a POINTS <<< "$DTAM_POINTS"
IFS='|' read -r CFG BETA K CHI CUT SEED <<< "${POINTS[$SLURM_ARRAY_TASK_ID]}"
echo "point $SLURM_ARRAY_TASK_ID: $CFG beta $BETA K $K chi $CHI cut $CUT seed $SEED"
run_py -m src.generative.energies "$CFG" --beta "$BETA" \
    --k "$K" --chi "$CHI" --cutoff "$CUT" --seed "$SEED"
