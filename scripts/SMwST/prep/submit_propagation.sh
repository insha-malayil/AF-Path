#!/bin/bash
#SBATCH --job-name=holo_prop_prep
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#
# Serial propagation prep of holo SMwST nodes, in ONE GPU allocation.
# Runs scripts/SMwST/prep/propagation_prep.py: per node graft -> build (VMD) ->
# minimize -> equilibrate -> cv_equil hold -> basin_check -> gate, from the seed node
# N-1 down to node 0 (START = N-1 prepares the seed node first, without graft and build).
# The driver gates each node on its output files and the basin-check exit code,
# and resumes from the last completed node on resubmission.
#
# Submit from the project root. Site settings: see configs/site.example.sh.
#   sbatch scripts/SMwST/prep/submit_propagation.sh <PATH_ROOT> <CONFIG> [START] [STOP]
#
# Full chain (N = smwst.num_images): START = N-1 relaxes the seed node N-1 (it keeps
# the 00_stage_nodes.py --graft-ligand pose and the 01 build), then nodes N-2 down to 0:
#   sbatch scripts/SMwST/prep/submit_propagation.sh \
#       <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml <N-1>
# Without START the run begins at N-2 (default STOP 0); any START below N-1 needs
# the seed's relaxed hold to exist.

set -euo pipefail

PATH_ROOT="${1:?Usage: sbatch submit_propagation.sh <PATH_ROOT> <CONFIG> [START] [STOP]}"
CONFIG="${2:?Usage: sbatch submit_propagation.sh <PATH_ROOT> <CONFIG> [START] [STOP]}"
START="${3:-}"
STOP="${4:-0}"

# Run from the repo root: under SLURM the script runs from a spool copy, so the
# repo root is SLURM_SUBMIT_DIR. Falls back to the script location for non-SLURM runs.
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
[ -f "$PROJECT_ROOT/pyproject.toml" ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $PROJECT_ROOT)" >&2; exit 2; }
PYTHON="${AFPATH_PYTHON:-python3}"

# Site environment (role: namd); see configs/site.example.sh. propagation_prep.py
# reads AFPATH_NAMD / AFPATH_VMD from the environment for the NAMD and VMD steps.
if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" namd; fi
command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON' not found; set AFPATH_PYTHON" >&2; exit 1; }

ARGS=(--path-root "$PATH_ROOT" --config "$CONFIG" --stop "$STOP")
[ -n "$START" ] && ARGS+=(--start "$START")

echo "============================================"
echo " Holo propagation prep"
echo " path_root : $PATH_ROOT"
echo " config    : $CONFIG"
echo " range     : start=${START:-default(N-2)} stop=$STOP"
echo " job       : ${SLURM_JOB_ID:-local} on $(hostname)"
echo " start     : $(date)"
echo " python    : $(command -v "$PYTHON")"
echo " namd      : $(command -v "${AFPATH_NAMD:-namd3}" || echo "not found: ${AFPATH_NAMD:-namd3}")"
echo " vmd       : $(command -v "${AFPATH_VMD:-vmd}" || echo "not found: ${AFPATH_VMD:-vmd}")"
echo "============================================"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true

cd "$PROJECT_ROOT"
exec "$PYTHON" scripts/SMwST/prep/propagation_prep.py "${ARGS[@]}"
