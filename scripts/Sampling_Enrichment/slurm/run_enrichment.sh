#!/bin/bash
#SBATCH --job-name=af_enrich
#SBATCH --nodes=10
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

# Sampling Enrichment (Step 1) as one multi-node SLURM job. ColabFold predictions
# are spread over every GPU in the allocation (nodes x GPUs per node). GPUs per
# node = the number of ids in prediction.cuda_devices in the config, which must
# match --gpus-per-node above.
#
# Usage (submit from the repo root): sbatch [-M <cluster>] [-p <gpu partition>] \
#     scripts/Sampling_Enrichment/slurm/run_enrichment.sh <CONFIG>
# e.g.  sbatch scripts/Sampling_Enrichment/slurm/run_enrichment.sh configs/<protein>/<variant>/sampling_config.yaml
# Site settings: see configs/site.example.sh.
# The --output/--error directory (logs/slurm/) must exist before submission.
#
# Python: this job runs the ColabFold environment's own `python` (activated by the
# site hook, role colabfold), not AFPATH_PYTHON. See configs/site.example.sh.

set -euo pipefail

CONFIG="${1:?Usage: sbatch run_enrichment.sh <CONFIG>  (e.g. configs/<protein>/<variant>/sampling_config.yaml)}"

cd "${SLURM_SUBMIT_DIR:?run under SLURM (sbatch) or set SLURM_SUBMIT_DIR}"
[ -f pyproject.toml ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $(pwd))" >&2; exit 2; }
PROJECT_ROOT="$(pwd)"

# Site environment (role: colabfold): activates the ColabFold env. Without it,
# colabfold_batch and the env's python must already be on PATH.
if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" colabfold; fi
command -v colabfold_batch >/dev/null 2>&1 || { echo "ERROR: colabfold_batch not found on PATH; set AFPATH_SITE_SETUP (role colabfold) or activate a ColabFold env" >&2; exit 1; }
command -v python >/dev/null 2>&1 || { echo "ERROR: python not found on PATH after the colabfold site hook" >&2; exit 1; }

# af_path is not installed in the ColabFold env; import it from the repo's src/ tree
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

echo "=== Sampling Enrichment (Multi-Node) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES ($SLURM_JOB_NODELIST)"
echo "GPUs/node: 2"
echo "Total GPUs: $((SLURM_JOB_NUM_NODES * 2))"
echo "Start: $(date)"
echo "Python: $(command -v python)"
echo "colabfold_batch: $(command -v colabfold_batch)"
echo ""

python scripts/Sampling_Enrichment/01_run_enrichment.py "$CONFIG"

echo ""
echo "Finished: $(date)"
