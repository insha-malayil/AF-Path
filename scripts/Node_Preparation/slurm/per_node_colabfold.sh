#!/bin/bash
#SBATCH --job-name=cf_node
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

# One ColabFold child job per prediction directory (one .a3m file).
# Submitted and polled by submit_and_wait() in src/af_path/utils/colabfold_coordinator.py,
# which resubmits a failed or timed-out job (up to max_retries times), so keep the
# walltime generous. Expect a few minutes per job with 5 models on one GPU.
# Site settings: see configs/site.example.sh. The driver submits this job and polls
# sacct on AFPATH_GPU_CLUSTER (when set).
#
# Args (all positional, all required):
#   $1 PRED_DIR     input/output directory (contains .a3m, receives PDBs)
#   $2 NUM_MODELS   --num-models
#   $3 NUM_SEEDS    --num-seeds
#   $4 NUM_RECYCLE  --num-recycle
#   $5 RANDOM_SEED  --random-seed
#
# Flags must match ColabFoldExecutor._build_colabfold_args in src/af_path/utils/executor_factory.py.

set -euo pipefail

PRED_DIR="${1:?need PRED_DIR}"
NUM_MODELS="${2:?need NUM_MODELS}"
NUM_SEEDS="${3:?need NUM_SEEDS}"
NUM_RECYCLE="${4:?need NUM_RECYCLE}"
RANDOM_SEED="${5:?need RANDOM_SEED}"

# Run from the directory the node-selection driver submitted from (the repo root); a relative
# PRED_DIR is relative to it.
cd "${SLURM_SUBMIT_DIR:?run under SLURM (sbatch) or set SLURM_SUBMIT_DIR}"

# Site environment (role: colabfold). The site file activates the ColabFold env;
# without it, colabfold_batch must already be on PATH. See configs/site.example.sh.
if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" colabfold; fi
command -v colabfold_batch >/dev/null 2>&1 || { echo "ERROR: colabfold_batch not found on PATH; set AFPATH_SITE_SETUP (role colabfold) or activate a ColabFold env" >&2; exit 1; }
echo " colabfold_batch: $(command -v colabfold_batch)"

echo "[$(date)] Starting ColabFold for $PRED_DIR (job ${SLURM_JOB_ID:-local}, seed=$RANDOM_SEED)"
echo " num_models=$NUM_MODELS num_seeds=$NUM_SEEDS num_recycle=$NUM_RECYCLE"

colabfold_batch \
 "$PRED_DIR" \
 "$PRED_DIR" \
 --num-models "$NUM_MODELS" \
 --num-seeds "$NUM_SEEDS" \
 --num-recycle "$NUM_RECYCLE" \
 --random-seed "$RANDOM_SEED"

echo "[$(date)] ColabFold finished for $PRED_DIR"
