#!/bin/bash
# Fallback location; a CLI --output (see usage below) overrides this.
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#
# Forward+reverse block-MBAR convergence diagnostic for one (run, case).
# Runs scripts/Umbrella_Sampling/analyze/pmf_convergence.py after all US windows have
# finished; outputs go to <case-dir>/analysis/convergence/.
#
# Pass --job-name and --output on the sbatch CLI (cannot use bash vars in #SBATCH).
# Submit from the repo root. CPU job. Site settings: see configs/site.example.sh.
# Usage:
#   sbatch [-M <cluster>] [-p <cpu partition>] \
#       --job-name=pmf_conv_<path>_<case> \
#       --output=<absolute case-dir>/analysis/convergence/pmf_conv_slurm_%j.out \
#       pmf_convergence_case.sbatch <path-root> <case-name> <config.yaml>
# <path-root> is the run folder (repo-relative or absolute), e.g. results/<protein>/<variant>/Path_A;
# <config.yaml> is that run's path config, e.g. examples/adk/configs/apo/path_a.yaml.
#
# Notes: the block diagnostic runs without subsampling, so each block fraction is a
# fraction of simulation time per window. The rmsd matrix is cached in
# rmsd_cache.npz and reused only while every window's DCD frame count is unchanged.

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <path-root> <case-name> <config.yaml>" >&2
    echo " e.g. $0 results/<protein>/<variant>/Path_A run1 <path_a config>.yaml" >&2
    exit 2
fi

PATH_ROOT="$1"
CASE_NAME="$2"
CONFIG="$3"
PATH_NAME="$(basename "$PATH_ROOT")"
case "$CONFIG" in
    *.yaml|*.yml) ;;
    *) echo "ERROR: 3rd argument must be the path config (.yaml), got '$CONFIG'" >&2
       exit 2 ;;
esac

# Site environment (role: analysis), e.g. a runtime library module the Python's
# numerical libraries link against. See configs/site.example.sh.
if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" analysis; fi

# Repository root (= submit directory) and a Python with the af_path dependencies.
PROJECT="${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f "$PROJECT/pyproject.toml" ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $PROJECT)" >&2; exit 2; }
PYTHON="${AFPATH_PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON' not found; set AFPATH_PYTHON" >&2; exit 1; }

cd "$PROJECT"

if [ ! -d "$PATH_ROOT" ]; then
    echo "ERROR: path root not found: $PATH_ROOT (relative paths resolve against $PROJECT)" >&2
    exit 3
fi
if [ ! -f "$CONFIG" ]; then
    echo "ERROR: config not found: $CONFIG (relative paths resolve against $PROJECT)" >&2
    exit 3
fi
CONV_DIR="$(cd "$PATH_ROOT" && pwd)/Free_Energy/Umbrella_Sampling/${CASE_NAME}/analysis/convergence"

mkdir -p "$CONV_DIR"

echo "=== Block-MBAR convergence ${PATH_NAME} ${CASE_NAME} starting at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo " Project: $PROJECT"
echo " Python: $(command -v "$PYTHON")"
echo " Path root: $PATH_ROOT"
echo " Config: $CONFIG"
echo " Case: $CASE_NAME"
echo " Out dir: $CONV_DIR"
echo " Job ID: ${SLURM_JOB_ID:-<not set>}"
echo " Host: $(hostname)"
echo

"$PYTHON" \
    scripts/Umbrella_Sampling/analyze/pmf_convergence.py \
    --path-root "$PATH_ROOT" \
    --config "$CONFIG" \
    --case-name "$CASE_NAME"

echo
echo "=== finished at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
ls -la "$CONV_DIR"
