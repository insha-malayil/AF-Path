#!/bin/bash
#SBATCH --job-name=smwst_cveq
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#
# CV-restrained equilibration of all SMwST nodes (SLURM job array).
# This is the FINAL prep step. Output is the starting point for SMwST production.
#
# Usage (submit from the project root):
#   sbatch --array=0-<num_images-1> --time=<HH:MM:SS> scripts/SMwST/prep/05_submit_cv_equil.sh \
#       <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml
# --array and --time have no #SBATCH default and must be given on submit;
# _gate_validate.sh passes them when it chains the stages (see its header).
# Prereq: 04_submit_equilibrate.sh completed AND 02_generate_colvars.py has been run

set -euo pipefail

PATH_ROOT="${1:?ERROR: Usage: sbatch 05_submit_cv_equil.sh <PATH_ROOT> <CONFIG>}"
CONFIG_ARG="${2:?ERROR: Usage: sbatch 05_submit_cv_equil.sh <PATH_ROOT> <CONFIG>}"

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
CPUS=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('slurm',{}).get('cpus_per_task', 4))")
# A CVEQ_STEPS already in the environment (e.g. `sbatch --export=ALL,CVEQ_STEPS=...`)
# overrides prep.cv_equil.steps from the config.
CVEQ_STEPS="${CVEQ_STEPS:-$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('cv_equil',{}).get('steps', 100000))")}"

export TOPPAR_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/toppar"
export STRUCT_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/nodes"
export NODE_IDX=${SLURM_ARRAY_TASK_ID}

# MD temperature from the optional config `md` section (md.temperature_K -> SIM_TEMP).
# Absent -> nothing exported -> template default (300 K).
# Present but null: the python call exits non-zero and set -e stops here.
SIM_TEMP=$($PYTHON -c "import sys,yaml; m=(yaml.safe_load(open('$CONFIG')).get('md') or {}); v=m.get('temperature_K'); sys.exit('md.temperature_K is null; set it in the config') if ('temperature_K' in m and v is None) else print('' if v is None else float(v))")
if [ -n "$SIM_TEMP" ]; then export SIM_TEMP; fi
export CVEQ_STEPS

# Ligand support (holo systems)
LIGAND_ENABLED=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(str(c.get('ligand',{}).get('enabled', False)).lower())")
if [ "$LIGAND_ENABLED" = "true" ]; then
    export LIGAND_ENABLED="true"
    export LIGAND_TOPOLOGY="$PROJECT_ROOT/$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c['ligand']['topology'])")"
    export LIGAND_TOPPAR="$LIGAND_TOPOLOGY"
    # Ligand restraint colvars
    LIG_COLVARS="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/colvars_ligand_restraint.conf"
    if [ -f "$LIG_COLVARS" ]; then
        export LIGAND_COLVARS_CONF="$LIG_COLVARS"
    fi
    # Ligand positional restraint k (NAMD constraintScaling on _ligand_constraints.pdb)
    LIG_CONSREF_K=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('cv_equil',{}).get('ligand_consref_k', 1.0))")
    export LIG_CONSREF_K
fi

NODE_LABEL=$(printf "node_%02d" $NODE_IDX)
LOG_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/logs/prep"
mkdir -p "$LOG_DIR"

# Redirect all output to log directory (SLURM can't use args in #SBATCH directives)
exec > "$LOG_DIR/${NODE_LABEL}_cv_equil.log" 2>&1

echo "============================================"
echo " CV Equilibration: $NODE_LABEL ($PATH_ROOT)"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Array task: ${SLURM_ARRAY_TASK_ID:-0}"
echo "Start: $(date)"
echo "NAMD: $(command -v "$NAMD")"
echo "Python: $(command -v "$PYTHON")"
echo ""

# Verify equilibration output exists
for f in "$STRUCT_DIR/${NODE_LABEL}_eq.coor" \
         "$STRUCT_DIR/${NODE_LABEL}_eq.vel" \
         "$STRUCT_DIR/${NODE_LABEL}_eq.xsc"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: Missing equilibration output: $f"
        echo " Run 04_submit_equilibrate.sh first."
        exit 1
    fi
done

# Verify colvars config exists
COLVARS_CONF="$STRUCT_DIR/${NODE_LABEL}_colvars.conf"
if [ ! -f "$COLVARS_CONF" ]; then
    echo "ERROR: Missing colvars config: $COLVARS_CONF"
    echo " Run 02_generate_colvars.py first."
    exit 1
fi

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true
echo ""

$NAMD +p${CPUS} +setcpuaffinity +devices 0 "$SCRIPT_DIR/05_cv_equil.namd"

# Verify output
if [ -f "$STRUCT_DIR/${NODE_LABEL}_cveq.coor" ] && \
   [ -f "$STRUCT_DIR/${NODE_LABEL}_cveq.vel" ]; then
    echo ""
    echo "OK: ${NODE_LABEL}_cveq.coor and _cveq.vel created"
    echo ""
    echo "Final prepared files for SMwST:"
    echo " PSF: $STRUCT_DIR/${NODE_LABEL}_ion.psf"
    echo " Coords: $STRUCT_DIR/${NODE_LABEL}_cveq.coor"
    echo " Vel: $STRUCT_DIR/${NODE_LABEL}_cveq.vel"
    echo " XSC: $STRUCT_DIR/${NODE_LABEL}_cveq.xsc"
    echo " Colvars: $COLVARS_CONF"
else
    echo "ERROR: CV equilibration output not found"
    exit 1
fi

echo "End: $(date)"
