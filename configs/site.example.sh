# configs/site.example.sh - AF-Path site settings (template; placeholders only)
#
# Copy this file outside the repository (e.g. ~/.config/af_path/site.env), fill it
# in, and source it from your shell start-up file:
#     [ -f ~/.config/af_path/site.env ] && . ~/.config/af_path/site.env
# Every variable is optional. Leave one unset to use the fallback shown.
# Jobs see these variables through sbatch's default --export=ALL (not with SBATCH_EXPORT=NONE).
# A non-null config value (slurm.account, slurm.coordinator.*, slurm.node_job.*)
# overrides the matching variable for jobs that AF-Path code submits.

# SLURM account (standard sbatch variable; applies to every job you submit).
# export SBATCH_ACCOUNT=<your-account>           # unset: sbatch default

# GPU jobs: SMwST node jobs, ColabFold child jobs, umbrella-sampling and
# image-equilibration arrays.
# export AFPATH_GPU_CLUSTER=<gpu-cluster>        # unset: no --cluster
# export AFPATH_GPU_PARTITION=<gpu-partition>    # unset: no --partition
# setup_us.py and equil_images.py write these into their sbatch files: set them in the
# shell that runs those two scripts.
# CPU job: the SMwST coordinator.
# export AFPATH_CPU_CLUSTER=<cpu-cluster>        # unset: no --cluster
# export AFPATH_CPU_PARTITION=<cpu-partition>    # unset: no --partition

# Binaries: absolute paths or names on PATH.
# export AFPATH_NAMD=/path/to/namd3             # unset: namd3
# export AFPATH_VMD=/path/to/vmd                # unset: vmd
# export AFPATH_PYTHON=/path/to/python          # unset: python3 (not used by ColabFold jobs)

# Site hook, sourced by job scripts as: source "$AFPATH_SITE_SETUP" <role>
# Roles: namd, analysis, colabfold. Keep the file POSIX-sh compatible.
# export AFPATH_SITE_SETUP="$HOME/.config/af_path/site_setup.sh"   # unset: nothing sourced

# Example site_setup.sh (a separate file):
# case "${1:-}" in
#   namd)      module load <cuda-module> ;;
#   analysis)  module load <runtime-library-module> 2>/dev/null || true ;;
#   colabfold) eval "$(conda shell.bash hook 2>/dev/null)"
#              conda activate /path/to/colabfold-env ;;
# esac
