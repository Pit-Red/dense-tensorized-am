#!/bin/bash
# Write the missing MPS checkpoints of finished points on the cluster, from the
# repository root:
#
#     bash cluster/slurm/backfill.sh CONFIG [options] [-- SELECTION]
#
# Points run before checkpoints existed have an artifact but no model; this
# rebuilds them as the runner did (src.generative.checkpoint) and saves each
# beside its artifact, in hash12/mps/. One array task per (beta, K, seed,
# chi_max) group, which shares one init across its cutoffs. Points that
# already have a checkpoint are skipped, so rerunning is safe.
#
# SELECTION narrows the grid, as src.generative.checkpoint's options:
#   --betas B..  --n-patterns K..  --chi-maxs C..  --cutoffs X..  --seeds S..
#
# Options:
#   -n N        at most N tasks (default: one per group)
#   -t TIME     time limit per task (default 01:30:00: K = 8000 at chi_max 200
#               measured ~15 min of init and ~5 min per cutoff)
#   -m MEM      memory per core (default 4G, as the runs that made the points)
#   --dry-run   print the commands instead of running them
#
# Example: every K = 8000, chi_max = 200 point of the snake-column MNIST sweep
#     bash cluster/slurm/backfill.sh configs/gen_paper_mnist_large.yaml \
#         -- --n-patterns 8000 --chi-maxs 200
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/../.."

usage() { sed -n '2,25p' "$SELF" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

[[ $# -ge 1 ]] || usage 1
[[ "$1" == "-h" || "$1" == "--help" ]] && usage
CONFIG="$1"; shift
TASKS="" TIME=01:30:00 MEM=4G DRY="" SELECT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) TASKS="$2"; shift 2 ;;
        -t) TIME="$2"; shift 2 ;;
        -m) MEM="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --) shift; SELECT="$*"; break ;;
        -h|--help) usage ;;
        *) echo "unknown option $1 (selection goes after --)" >&2; usage 1 ;;
    esac
done
[[ -f "$CONFIG" ]] || { echo "no config $CONFIG" >&2; exit 1; }

source cluster/slurm/env.sh
require_account

# Groups with at least one point still missing its checkpoint.
# shellcheck disable=SC2086
OPEN=$(run_py - "$CONFIG" $SELECT <<'EOF'
import sys
from pathlib import Path
from src.generative import checkpoint
from src.generative.config import ExperimentConfig
args = checkpoint.parse_selection(sys.argv[2:])
cfg = ExperimentConfig.from_yaml(sys.argv[1])
points = checkpoint._selected(cfg, **args)
print(sum(1 for g in checkpoint.backfill_groups(cfg, **args)
          if any(not Path(checkpoint.path(cfg, p)).is_file() for p in points
                 if (p.beta, p.n_patterns, p.seed, p.chi_max) == g)))
EOF
)
if [[ "$OPEN" -eq 0 ]]; then
    echo "every selected point already has its checkpoint"
    exit 0
fi
[[ -z "$TASKS" || "$TASKS" -gt "$OPEN" ]] && TASKS="$OPEN"
echo "$OPEN group(s) to back-fill in $TASKS task(s)"

CMD=(sbatch --parsable --array="0-$((TASKS - 1))"
     --mem-per-cpu="$MEM" --time="$TIME"
     --export="ALL,DTAM_CONFIG=$CONFIG,DTAM_SELECT=$SELECT"
     cluster/slurm/backfill.sbatch)
if [[ -n "$DRY" ]]; then
    echo "+ ${CMD[*]}"
else
    JOB=$("${CMD[@]}")
    echo "job array $JOB: $TASKS task(s), $MEM per core, $TIME each"
    echo "logs: logs/dtam-backfill-${JOB}_*.out"
fi
