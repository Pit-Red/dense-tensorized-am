# Settings for running on a Slurm cluster. Sourced by every script in
# cluster/slurm/. Site-specific values (account, partitions, storage paths,
# modules) go in cluster/slurm/site.sh, which is sourced first if present and
# is not tracked; see site.example.sh.

SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
[[ -f "$SLURM_DIR/site.sh" ]] && source "$SLURM_DIR/site.sh"

# The Slurm account the jobs are billed to (--account). Empty: Slurm's default.
export DTAM_ACCOUNT="${DTAM_ACCOUNT:-}"
# Partitions for job arrays (one worker per task) and for whole-node jobs
# (submit.sh --nodes). Empty: the cluster's default partition.
export DTAM_PARTITION="${DTAM_PARTITION:-}"
export DTAM_NODE_PARTITION="${DTAM_NODE_PARTITION:-$DTAM_PARTITION}"
# Cores per node, for whole-node jobs.
export DTAM_NODE_CORES="${DTAM_NODE_CORES:-128}"
# sbatch reads these for every job, including the ones submitted by hand.
[[ -n "$DTAM_ACCOUNT" ]] && export SBATCH_ACCOUNT="$DTAM_ACCOUNT"
[[ -n "$DTAM_PARTITION" ]] && export SBATCH_PARTITION="$DTAM_PARTITION"

# STORAGE. results/ holds one .npz per point and the queue one JSON record per
# point, which can exhaust a home-directory file quota. Set DTAM_STORAGE to a
# scratch directory to keep results/ and logs/ there, linked from the
# repository so every path stays the same. Empty: both stay in the repository.
export DTAM_STORAGE="${DTAM_STORAGE-}"

# Python runtime: "venv" (default) or "container" (one image file instead of
# thousands of small files, which parallel file systems handle badly when
# hundreds of tasks import numpy at once).
export DTAM_RUNTIME="${DTAM_RUNTIME:-venv}"
export DTAM_VENV="${DTAM_VENV:-$PWD/.venv}"
export DTAM_SIF="${DTAM_SIF:-$PWD/containers/dtam-cpu.sif}"
# Paths the container must see, passed to `singularity exec --bind`.
DTAM_BIND="${DTAM_BIND:-$PWD}"

# require_account: stop if the cluster needs an account and none is set.
# Only submitting jobs needs it; setup does not.
require_account() {
    if [[ -n "${DTAM_REQUIRE_ACCOUNT:-}" && -z "$DTAM_ACCOUNT" ]]; then
        echo "set DTAM_ACCOUNT (in cluster/slurm/site.sh or the environment)" \
             "to the account your jobs are billed to" >&2
        exit 1
    fi
}

# run_py ARGS...: python inside the chosen runtime.
run_py() {
    if [[ "$DTAM_RUNTIME" == "container" ]]; then
        singularity exec --bind "$DTAM_BIND" "$DTAM_SIF" python "$@"
    else
        "$DTAM_VENV/bin/python" "$@"
    fi
}

# Pin every BLAS / OpenMP pool to the cores Slurm gave this task: unpinned,
# each of N workers on a node would start one thread per core of the node.
pin_threads() {
    local n="${SLURM_CPUS_PER_TASK:-1}"
    export OMP_NUM_THREADS="$n" OPENBLAS_NUM_THREADS="$n" MKL_NUM_THREADS="$n"
    export NUMEXPR_NUM_THREADS="$n"
}
