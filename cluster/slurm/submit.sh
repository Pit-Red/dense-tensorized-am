#!/bin/bash
# Run a generation experiment on a Slurm cluster, from the repository root:
#
#     bash cluster/slurm/submit.sh CONFIG [options]
#
# Checks which points are already done (in generation.db, or finished in the
# queue and not yet merged) and stops there if none is left. Otherwise plans
# the open points on the login node, submits at most one worker per open
# point, and submits a merge job that runs after them. Rerun the same command
# to resume: points left half-done by a time limit are picked up again.
#
# Options:
#   -n N        workers (default 64)
#   -c C        cores per worker = BLAS threads (default 1)
#   -t TIME     time limit per worker, HH:MM:SS or D-HH:MM:SS (default 04:00:00)
#   -m MEM      memory per core (default 4G: 1.6G peak measured at K = 1000,
#               chi_max 128, in the init)
#   --nodes N   run on N whole nodes (DTAM_NODE_PARTITION) instead of a job
#               array; then -n is ignored and each node runs
#               DTAM_NODE_CORES / C workers
#   --retry-failed  rerun points whose last attempt failed
#   --dry-run   print the commands instead of running them
#
# Choosing N and C: the points are independent and single points are
# moderately sized, so throughput is best with many 1-core workers; more
# cores per worker only shorten the slowest points (K >= 5000, chi_max 128).
# The run takes about max(total work / N, longest point).
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/../.."

usage() { sed -n '2,26p' "$SELF" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

[[ $# -ge 1 ]] || usage 1
[[ "$1" == "-h" || "$1" == "--help" ]] && usage
CONFIG="$1"; shift
WORKERS=64 CPUS=1 TIME=04:00:00 MEM=4G NODES="" RETRY="" DRY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) WORKERS="$2"; shift 2 ;;
        -c) CPUS="$2"; shift 2 ;;
        -t) TIME="$2"; shift 2 ;;
        -m) MEM="$2"; shift 2 ;;
        --nodes) NODES="$2"; shift 2 ;;
        --retry-failed) RETRY="--retry-failed"; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage ;;
        *) echo "unknown option $1" >&2; usage 1 ;;
    esac
done
[[ -f "$CONFIG" ]] || { echo "no config $CONFIG" >&2; exit 1; }

source cluster/slurm/env.sh

echo "== check"
OPEN=$(run_py -m src.cluster todo "$CONFIG" $RETRY)
if [[ "$OPEN" -eq 0 ]]; then
    echo "  nothing to run. If workers finished since the last merge:"
    echo "  source cluster/slurm/env.sh && run_py -m src.cluster merge $CONFIG"
    exit 0
fi
require_account

# Seconds in a Slurm time limit, read as sbatch reads it: M, M:S, H:M:S,
# D-H, D-H:M or D-H:M:S.
seconds() {
    local t="$1" days=""
    if [[ "$t" == *-* ]]; then days="${t%%-*}"; t="${t#*-}"; fi
    IFS=: read -r -a p <<< "$t"
    local h=0 m=0 s=0
    if [[ -n "$days" ]]; then           # after a day count: H[:M[:S]]
        h=$((10#${p[0]})); m=$((10#${p[1]:-0})); s=$((10#${p[2]:-0}))
    else
        case ${#p[@]} in
            1) m=$((10#${p[0]})) ;;
            2) m=$((10#${p[0]})); s=$((10#${p[1]})) ;;
            *) h=$((10#${p[0]})); m=$((10#${p[1]})); s=$((10#${p[2]})) ;;
        esac
    fi
    echo $(( ${days:-0} * 86400 + h * 3600 + m * 60 + s ))
}
# Stop taking new points 45 min before the limit (a quarter of it if
# shorter): the slowest point takes ~30 min, and one killed midway is lost.
LIMIT=$(seconds "$TIME")
MARGIN=$(( LIMIT / 4 < 2700 ? LIMIT / 4 : 2700 ))
STOP_AFTER=$(( LIMIT - MARGIN ))

run() { if [[ -n "$DRY" ]]; then echo "+ $*"; else "$@"; fi; }
submit() {   # sbatch, echoing the job id
    if [[ -n "$DRY" ]]; then echo "+ sbatch $*" >&2; echo 0; return; fi
    sbatch --parsable "$@"
}

echo "== plan"
run run_py -m src.cluster plan "$CONFIG" $RETRY

if [[ -z "$NODES" && "$WORKERS" -gt "$OPEN" ]]; then
    echo "  $OPEN open points: $OPEN workers instead of $WORKERS"
    WORKERS="$OPEN"
elif [[ -n "$NODES" ]] && (( NODES * (DTAM_NODE_CORES / CPUS) > OPEN )); then
    echo "  warning: $((NODES * (DTAM_NODE_CORES / CPUS))) workers for $OPEN open points;" \
         "the rest will sit idle" >&2
fi

EXPORT="ALL,DTAM_CONFIG=$CONFIG,DTAM_STOP_AFTER=$STOP_AFTER"
echo "== workers"
if [[ -n "$NODES" ]]; then
    PER_NODE=$((DTAM_NODE_CORES / CPUS))
    JOB=$(submit ${DTAM_NODE_PARTITION:+--partition="$DTAM_NODE_PARTITION"} --nodes="$NODES" \
        --ntasks-per-node="$PER_NODE" --cpus-per-task="$CPUS" \
        --time="$TIME" --export="$EXPORT" cluster/slurm/node.sbatch)
    echo "  job $JOB: $NODES node(s) x $PER_NODE workers x $CPUS core(s)"
else
    JOB=$(submit --array="0-$((WORKERS - 1))" \
        --cpus-per-task="$CPUS" --mem-per-cpu="$MEM" --time="$TIME" \
        --export="$EXPORT" cluster/slurm/work.sbatch)
    echo "  job array $JOB: $WORKERS workers x $CPUS core(s), $MEM per core"
fi
echo "  each stops taking points after $((STOP_AFTER / 60)) min of $((LIMIT / 60))"

echo "== merge"
MERGE=$(submit --dependency="afterany:$JOB" \
    --export="ALL,DTAM_CONFIG=$CONFIG" cluster/slurm/merge.sbatch)
echo "  job $MERGE runs after $JOB"
echo
echo "watch:   squeue --me;  source cluster/slurm/env.sh && run_py -m src.cluster status $CONFIG"
echo "logs:    logs/dtam-*.out"
