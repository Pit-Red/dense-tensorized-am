# Site settings for cluster/slurm/. Copy to cluster/slurm/site.sh (not
# tracked) and edit; env.sh sources it before applying its defaults.

# export DTAM_ACCOUNT=my_project          # sbatch --account
# export DTAM_REQUIRE_ACCOUNT=1           # refuse to submit without one
# export DTAM_PARTITION=cpu               # job arrays
# export DTAM_NODE_PARTITION=cpu_node     # whole-node jobs (submit.sh --nodes)
# export DTAM_NODE_CORES=128              # cores per node
# export DTAM_STORAGE=/scratch/$USER/dense-tensorized-am   # results/, logs/

# A container runtime instead of a venv:
# export DTAM_RUNTIME=container
# export DTAM_SIF=/path/to/dtam-cpu.sif
# export DTAM_BIND=/scratch,/home
# site_build_container() {   # called by setup.sh; must write $DTAM_SIF
#     singularity build "$DTAM_SIF" docker://...
# }

# Modules the login and compute nodes need:
# module load python/3.12
