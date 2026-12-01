#!/bin/bash
# regrow_heavy_atoms.sh: Regrow sidechain heavy atoms on Path_0's backbone-only
# morph PDBs, so that the downstream `01_determine_box.tcl` computes a bounding
# box from the full heavy-atom extent (matching Path A's input format).
#
# Backs up the original backbone-only PDBs to structures_backbone_backup/ first,
# then overwrites the structures/node_NN.pdb files with the regrown heavy-atom
# versions.
#
# Usage:
#   bash examples/adk/scripts/path0/regrow_heavy_atoms.sh <PATH_ROOT>
#   e.g.
#   bash examples/adk/scripts/path0/regrow_heavy_atoms.sh results/adk/apo/Path_0

set -euo pipefail

PATH_ROOT="${1:?ERROR: PATH_ROOT argument required (e.g., results/adk/apo/Path_0)}"

PROJECT_ROOT="${AFPATH_ROOT:-$(pwd)}"   # repository root: run from it or set AFPATH_ROOT
VMD="${AFPATH_VMD:-vmd}"   # see configs/site.example.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STRUCTURES_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/structures"
TOPPAR_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/toppar"
BACKUP_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/structures_backbone_backup"
LOG_DIR="$PROJECT_ROOT/logs/adk/apo/path_0/node_prep"

mkdir -p "$LOG_DIR"

echo "=== regrow_heavy_atoms.sh starting at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "  Structures dir: $STRUCTURES_DIR"
echo "  Toppar dir:     $TOPPAR_DIR"
echo "  Backup dir:     $BACKUP_DIR"
echo "  Log dir:        $LOG_DIR"
echo ""

# Sanity checks
if [ ! -d "$STRUCTURES_DIR" ]; then
    echo "ERROR: structures dir not found: $STRUCTURES_DIR" >&2
    exit 2
fi
if [ ! -d "$TOPPAR_DIR" ]; then
    echo "ERROR: toppar dir not found: $TOPPAR_DIR" >&2
    echo "       Run: python scripts/SMwST/prep/00_create_refs.py $PATH_ROOT examples/adk/configs/apo/path_0.yaml" >&2
    exit 2
fi

# Step 1: Backup the original backbone-only PDBs (skip if already backed up)
if [ ! -d "$BACKUP_DIR" ]; then
    echo "Backing up original backbone-only PDBs -> $BACKUP_DIR"
    mkdir -p "$BACKUP_DIR"
    cp "$STRUCTURES_DIR"/node_*.pdb "$BACKUP_DIR/"
    echo "  Backed up $(ls "$BACKUP_DIR"/node_*.pdb | wc -l) files"
else
    echo "Backup dir already exists at $BACKUP_DIR. Keeping it and regrowing from the backed-up PDBs."
    # Restore from the backup so a second run does not regrow already-regrown files
    echo "Restoring backbone-only PDBs from backup before regrowing..."
    cp "$BACKUP_DIR"/node_*.pdb "$STRUCTURES_DIR/"
fi
echo ""

# Step 2: Regrow each frame
for pdb in "$STRUCTURES_DIR"/node_*.pdb; do
    node_label=$(basename "$pdb" .pdb)
    log="$LOG_DIR/${node_label}_regrow.log"
    echo "--- Regrowing $node_label ---"
    "$VMD" -dispdev text -e "$SCRIPT_DIR/regrow_one_node.tcl" \
           -args "$pdb" "$TOPPAR_DIR" > "$log" 2>&1
    if [ -f "$pdb" ]; then
        atom_count=$(grep -c "^ATOM" "$pdb" || true)
        echo "  OK: $pdb now has $atom_count heavy atoms"
    else
        echo "  ERROR: $pdb was not produced; check $log" >&2
        exit 3
    fi
done

echo ""
echo "=== regrow_heavy_atoms.sh complete at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo ""
echo "Next: re-submit the build chain:"
echo "  sbatch scripts/SMwST/prep/01_run_build_all.sh $PATH_ROOT examples/adk/configs/apo/path_0.yaml"
