#!/bin/bash
#SBATCH --job-name=smwst_min
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#
# Minimization of all SMwST nodes (SLURM job array).
# Each array task minimizes one node on a single GPU.
#
# Usage (submit from the project root):
#   sbatch --array=0-<num_images-1> --time=<HH:MM:SS> scripts/SMwST/prep/03_submit_minimize.sh \
#       <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml
# --array and --time have no #SBATCH default and must be given on submit;
# _gate_validate.sh passes them when it chains the stages (see its header).

set -euo pipefail

PATH_ROOT="${1:?ERROR: Usage: sbatch 03_submit_minimize.sh <PATH_ROOT> <CONFIG>}"
CONFIG_ARG="${2:?ERROR: Usage: sbatch 03_submit_minimize.sh <PATH_ROOT> <CONFIG>}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    PROJECT_ROOT="$SLURM_SUBMIT_DIR"
    SCRIPT_DIR="$PROJECT_ROOT/scripts/SMwST/prep"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
fi
[ -f "$PROJECT_ROOT/pyproject.toml" ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $PROJECT_ROOT)" >&2; exit 2; }
PYTHON="${AFPATH_PYTHON:-python3}"
case "$CONFIG_ARG" in /*) CONFIG="$CONFIG_ARG" ;; *) CONFIG="$PROJECT_ROOT/$CONFIG_ARG" ;; esac

# Site environment (role: namd) and binaries; see configs/site.example.sh.
if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" namd; fi
NAMD="${AFPATH_NAMD:-namd3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON' not found; set AFPATH_PYTHON" >&2; exit 1; }
command -v "$NAMD" >/dev/null 2>&1 || { echo "ERROR: NAMD '$NAMD' not found; set AFPATH_NAMD" >&2; exit 1; }

# Read config
NUM_NODES=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c['smwst']['num_images'])")
MIN_STEPS1=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('minimize',{}).get('stage1_steps', 5000))")
MIN_STEPS2=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('minimize',{}).get('stage2_steps', 5000))")
MIN_STEPS3=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('minimize',{}).get('stage3_steps', 5000))")
CPUS=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('slurm',{}).get('cpus_per_task', 4))")

export TOPPAR_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/toppar"
export STRUCT_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/nodes"
export NODE_IDX=${SLURM_ARRAY_TASK_ID}
export MIN_STEPS1 MIN_STEPS2 MIN_STEPS3

# Ligand support (holo systems)
LIGAND_ENABLED=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(str(c.get('ligand',{}).get('enabled', False)).lower())")
if [ "$LIGAND_ENABLED" = "true" ]; then
    export LIGAND_ENABLED="true"
    export LIGAND_TOPOLOGY="$PROJECT_ROOT/$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c['ligand']['topology'])")"
    export LIGAND_TOPPAR="$LIGAND_TOPOLOGY"
fi

NODE_LABEL=$(printf "node_%02d" $NODE_IDX)
LOG_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/logs/prep"
mkdir -p "$LOG_DIR"

# Redirect all output to log directory (SLURM can't use args in #SBATCH directives)
exec > "$LOG_DIR/${NODE_LABEL}_minimize.log" 2>&1

echo "============================================"
echo " Minimization: $NODE_LABEL ($PATH_ROOT)"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Array task: ${SLURM_ARRAY_TASK_ID:-0}"
echo "Start: $(date)"
echo "NAMD: $(command -v "$NAMD")"
echo "Python: $(command -v "$PYTHON")"
echo ""

# Verify input files exist
for f in "$STRUCT_DIR/${NODE_LABEL}_ion.psf" \
         "$STRUCT_DIR/${NODE_LABEL}_ion.pdb" \
         "$STRUCT_DIR/${NODE_LABEL}_cell.dat" \
         "$STRUCT_DIR/${NODE_LABEL}_constraints.pdb"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: Missing input file: $f"
        exit 1
    fi
done

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo ""

$NAMD +p${CPUS} +setcpuaffinity +devices 0 "$SCRIPT_DIR/03_minimize.namd"

# Verify output
if [ -f "$STRUCT_DIR/${NODE_LABEL}_min.coor" ]; then
    echo ""
    echo "OK: ${NODE_LABEL}_min.coor created"
else
    echo "ERROR: Minimization output not found"
    exit 1
fi

echo "End: $(date)"
