#!/bin/bash
# Merge the finished records into generation.db once the workers are gone.
# Submitted by cluster/slurm/submit.sh with --dependency=afterany:<workers>,
# so it runs whether the workers finished or hit their time limit.
#SBATCH --job-name=dtam-merge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source cluster/slurm/env.sh
run_py -m src.cluster merge "$DTAM_CONFIG"
run_py -m src.cluster status "$DTAM_CONFIG"
