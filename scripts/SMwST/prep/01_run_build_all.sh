#!/bin/bash
#SBATCH --job-name=smwst_build
# Fallback location; the trailing block moves this into the per-path prep log dir.
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#
# 01_run_build_all.sh
# Entry point of the SMwST prep chain. Copies the CHARMM36m toppar files if
# needed, optionally aligns the nodes (00_align_nodes.py), determines one global
# bounding box (01_determine_box.tcl) so every node gets the same box, then builds
# PSF, solvates and ionizes all SMwST nodes sequentially (01_build_psf_solvate.tcl).
#
# Input:  <PATH_ROOT>/SMwST/inputs/structures/node_NN*.pdb (node_00 ... node_<N-1>, N = smwst.num_images).
#         Apo: staged from Node_Selection/selected_nodes/structures/ by 00_stage_nodes.py
#         (run it first). Holo: grafted by 00_stage_nodes.py --graft-ligand (run it first);
#         after 02_generate_colvars.py, propagation_prep.py prepares the seed node N-1 and
#         re-grafts and rebuilds nodes N-2 .. 0 one at a time.
# Output: <PATH_ROOT>/SMwST/inputs/nodes/ (node_NN_ion.psf/.pdb, _cell.dat, _constraints.pdb)
# Next:   00_create_refs.py (PCA/RMSD CVs or anchored endpoints), 02_generate_colvars.py,
#         then 03_submit_minimize.sh -> 04 -> 05 (03 is printed at the end; see _gate_validate.sh).
#
# Usage (submit from the project root):
#   sbatch scripts/SMwST/prep/01_run_build_all.sh <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml

set -euo pipefail

# ============================================================
# Parse arguments
# ============================================================
PATH_ROOT="${1:?ERROR: Usage: sbatch 01_run_build_all.sh <PATH_ROOT> <CONFIG>}"
CONFIG="${2:?ERROR: Usage: sbatch 01_run_build_all.sh <PATH_ROOT> <CONFIG>}"

# ============================================================
# Resolve paths
# ============================================================
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    PROJECT_ROOT="$SLURM_SUBMIT_DIR"
    SCRIPT_DIR="$PROJECT_ROOT/scripts/SMwST/prep"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
fi
[ -f "$PROJECT_ROOT/pyproject.toml" ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $PROJECT_ROOT)" >&2; exit 2; }
# Binaries: set AFPATH_PYTHON / AFPATH_VMD (see configs/site.example.sh), else PATH.
PYTHON="${AFPATH_PYTHON:-python3}"
VMD="${AFPATH_VMD:-vmd}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON' not found; set AFPATH_PYTHON" >&2; exit 1; }
command -v "$VMD" >/dev/null 2>&1 || { echo "ERROR: VMD '$VMD' not found; set AFPATH_VMD" >&2; exit 1; }
echo "Python: $(command -v "$PYTHON")"
echo "VMD: $(command -v "$VMD")"

# Read config values via Python
case "$CONFIG" in /*) ;; *) CONFIG="$PROJECT_ROOT/$CONFIG" ;; esac
NUM_NODES=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c['smwst']['num_images'])")
PAD=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('solvate_padding', 15.0))")
ION_CONC=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('prep',{}).get('ion_concentration', 0.15))")
# prep.his_patch_resids is required (no default): a missing or null key stops the
# build with a clear message.
HIS_RESIDS=$($PYTHON -c '
import sys, yaml
cfg = sys.argv[1]
r = ((yaml.safe_load(open(cfg)) or {}).get("prep") or {}).get("his_patch_resids")
if r is None:
    sys.exit("ERROR: prep.his_patch_resids is missing or null in " + cfg + ". List the HIS "
             "residue IDs to patch as HSE (neutral epsilon), or [] to keep every HIS as HSD. "
             "HIS protonation has no default.")
if not isinstance(r, list) or not all(isinstance(x, int) for x in r):
    sys.exit("ERROR: prep.his_patch_resids must be a list of residue IDs, got %r" % (r,))
print(" ".join(str(x) for x in r))
' "$CONFIG")

# Source node PDBs
export NODE_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/structures"
# Output goes to SMwST/inputs/nodes/ (build products: PSF, PDB, cell, constraints)
export OUTPUT_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/nodes"
export TOPPAR_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/toppar"
LOG_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/logs/prep"

export NUM_NODES PAD ION_CONC HIS_RESIDS

# Ligand support (holo systems)
LIGAND_ENABLED=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(str(c.get('ligand',{}).get('enabled', False)).lower())")
if [ "$LIGAND_ENABLED" = "true" ]; then
    export LIGAND_ENABLED="true"
    export LIGAND_TOPOLOGY="$PROJECT_ROOT/$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c['ligand']['topology'])")"
    echo "Ligand: ENABLED (topology=$LIGAND_TOPOLOGY)"
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

echo "============================================"
echo " Build all $PATH_ROOT SMwST nodes"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Path root: $PATH_ROOT"
echo "Num nodes: $NUM_NODES"
echo "Padding: $PAD A"
echo "Ion conc: $ION_CONC M"
echo "HIS patch: $HIS_RESIDS"
echo "Node PDBs: $NODE_DIR"
echo "Output: $OUTPUT_DIR"
echo "Start: $(date)"
echo ""

# ============================================================
# Step 0: Copy toppar files if not already present
# ============================================================
if [ ! -f "$TOPPAR_DIR/par_all36m_prot.prm" ]; then
    TOPPAR_SRC="$PROJECT_ROOT/reference/toppar"
    if [ -d "$TOPPAR_SRC" ] && [ -f "$TOPPAR_SRC/par_all36m_prot.prm" ]; then
        echo "Copying toppar files from reference/toppar/..."
        cp "$TOPPAR_SRC"/* "$TOPPAR_DIR/"
    else
        echo "ERROR: No toppar files found. Place CHARMM36m files in $TOPPAR_DIR or reference/toppar/"
        echo "       (python3 scripts/SMwST/prep/fetch_charmm_toppar.py downloads and verifies them)"
        exit 1
    fi
fi

# ============================================================
# Step 0.5: Align node structures to a common CORE frame (optional)
# ============================================================
ALIGN_NODES=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(str(c.get('prep',{}).get('align_nodes', False)).lower())")
if [ "$ALIGN_NODES" = "true" ]; then
    echo "--- Step 0.5: Align nodes to common CORE frame ---"
    if ! $PYTHON "$SCRIPT_DIR/00_align_nodes.py" "$PATH_ROOT" "$CONFIG" > "$LOG_DIR/align_nodes.log" 2>&1; then
        echo "ERROR: node alignment failed. Check $LOG_DIR/align_nodes.log"
        exit 1
    fi
    tail -3 "$LOG_DIR/align_nodes.log"
else
    echo "--- Step 0.5: node alignment disabled (prep.align_nodes != true) ---"
fi

# ============================================================
# Step 1: Determine global bounding box
# ============================================================
echo "--- Step 1: Global bounding box ---"
$VMD -dispdev text -e "$SCRIPT_DIR/01_determine_box.tcl" > "$LOG_DIR/box_log.txt" 2>&1

if [ ! -f "$OUTPUT_DIR/box_dimensions.dat" ]; then
    echo "ERROR: box_dimensions.dat not created. Check $LOG_DIR/box_log.txt"
    exit 1
fi
echo "Box dimensions:"
cat "$OUTPUT_DIR/box_dimensions.dat"
echo ""

# ============================================================
# Step 2: Build PSF, solvate, ionize all nodes
# ============================================================
echo "--- Step 2: Build PSF, solvate, ionize ---"
LAST_NODE=$((NUM_NODES - 1))
for i in $(seq 0 $LAST_NODE); do
    node_label=$(printf "node_%02d" $i)
    echo ""
    echo "--- Processing $node_label ($((i+1))/$NUM_NODES) ---"
    $VMD -dispdev text -e "$SCRIPT_DIR/01_build_psf_solvate.tcl" -args $i \
        > "$LOG_DIR/${node_label}_build.log" 2>&1

    if [ -f "$OUTPUT_DIR/${node_label}_ion.psf" ] && [ -f "$OUTPUT_DIR/${node_label}_ion.pdb" ]; then
        echo " OK: ${node_label}_ion.psf and ${node_label}_ion.pdb created"
    else
        echo " ERROR: Build failed for $node_label. Check $LOG_DIR/${node_label}_build.log"
        exit 1
    fi
done

# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================"
echo " Build complete"
echo "============================================"
echo "PSF files: $(ls "$OUTPUT_DIR"/*_ion.psf 2>/dev/null | wc -l)"
echo "PDB files: $(ls "$OUTPUT_DIR"/*_ion.pdb 2>/dev/null | wc -l)"
echo "Cell files: $(ls "$OUTPUT_DIR"/*_cell.dat 2>/dev/null | wc -l)"
echo "Constraint PDBs: $(ls "$OUTPUT_DIR"/*_constraints.pdb 2>/dev/null | wc -l)"
echo ""
echo "End: $(date)"
echo "Next (from the project root): scripts/SMwST/prep/00_create_refs.py $PATH_ROOT $2, then scripts/SMwST/prep/02_generate_colvars.py $PATH_ROOT $2,"
echo "then sbatch --array=0-$LAST_NODE --time=<HH:MM:SS> scripts/SMwST/prep/03_submit_minimize.sh $PATH_ROOT $2 + _gate_validate.sh (apo) or submit_propagation.sh (holo)"

# Move SLURM output (written to logs/slurm/ per the #SBATCH directive above) into
# the per-path prep log directory.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SLURM_OUT="$PROJECT_ROOT/logs/slurm/${SLURM_JOB_NAME:-smwst_build}-${SLURM_JOB_ID}.out"
    [ -f "$SLURM_OUT" ] && mv "$SLURM_OUT" "$LOG_DIR/build_all.log"
fi
