#!/bin/bash
#SBATCH --job-name=node_selection
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00

# Node-selection driver: runs the selection phases and submits one ColabFold
# child job per prediction directory (Phase 2: per node x shuffle; Phase 3,
# sequence-space interpolation: per hybrid MSA). Child resources are set in per_node_colabfold.sh.
#
# Usage (submit from the repo root): sbatch scripts/Node_Preparation/slurm/run_node_selection.sh <CONFIG>
# e.g.  sbatch scripts/Node_Preparation/slurm/run_node_selection.sh configs/<protein>/<variant>/<path>.yaml
# Site settings: see configs/site.example.sh.
# logs/slurm/ must exist (mkdir -p logs/slurm).

set -euo pipefail

CONFIG="${1:?Usage: sbatch run_node_selection.sh <CONFIG>}"

cd "${SLURM_SUBMIT_DIR:?run under SLURM (sbatch) or set SLURM_SUBMIT_DIR}"
[ -f pyproject.toml ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $(pwd))" >&2; exit 2; }

PYTHON_CMD="${AFPATH_PYTHON:-python3}"
command -v "$PYTHON_CMD" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON_CMD' not found; set AFPATH_PYTHON" >&2; exit 1; }
PATH_NAME=$($PYTHON_CMD -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1])).get("path_name") or "")' "$CONFIG" 2>/dev/null || true)
PATH_NAME="${PATH_NAME:-$(basename "$CONFIG" .yaml)}"
# Log family is derived from the CONFIG path (.../configs/<system>/<case>/<file>.yaml).
CFG_FAMILY=$(dirname "${CONFIG#*configs/}")
LOG_DIR="logs/${CFG_FAMILY}/$(echo "$PATH_NAME" | tr '[:upper:]' '[:lower:]' | tr ' ' '_')/node_selection"
mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/node_selection_${SLURM_JOB_ID:-local}.out" 2> "${LOG_DIR}/node_selection_${SLURM_JOB_ID:-local}.err"

echo "=========================================="
echo "Node-selection driver"
echo "=========================================="
echo " Job ID: ${SLURM_JOB_ID:-local}"
echo " Cluster: ${SLURM_CLUSTER_NAME:-?} / ${SLURM_JOB_PARTITION:-?} (node-selection driver)"
echo " Children: per_node_colabfold.sh, one ColabFold job per prediction directory"
echo " Config: $CONFIG"
echo " Path: $PATH_NAME"
echo " Log dir: $LOG_DIR"
echo " Python: $(command -v "$PYTHON_CMD")"
echo ""

$PYTHON_CMD scripts/Node_Preparation/run_node_selection.py "$CONFIG"
