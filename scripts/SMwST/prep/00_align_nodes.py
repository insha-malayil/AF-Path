#!/usr/bin/env python3
"""Align SMwST node PDBs to a common core frame before solvation-box determination.

No-op unless ``prep.align_nodes: true`` in the config. Superimposes every node PDB in
<PATH_ROOT>/SMwST/inputs/structures/ onto node_00 using prep.align_selection (or
ligand.grafting.superimpose_selection), in place; protein and ligand move together.
The original PDBs are copied to SMwST/inputs/structures_prealign_backup/ first.
Called by 01_run_build_all.sh.

Usage:
    python scripts/SMwST/prep/00_align_nodes.py <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml
"""
import argparse
import sys
from pathlib import Path

from af_path.smwst.node_alignment import align_all_nodes
from af_path.utils.config import load_config, resolve_project_root


def resolve_selection(config: dict) -> str | None:
    """prep.align_selection, falling back to ligand.grafting.superimpose_selection."""
    sel = config.get("prep", {}).get("align_selection")
    if sel:
        return sel
    return config.get("ligand", {}).get("grafting", {}).get("superimpose_selection")


def main() -> None:
    parser = argparse.ArgumentParser(description="Align node PDBs to a common core frame")
    parser.add_argument("path_root", type=Path, help="e.g. results/adk/holo/Path_A")
    parser.add_argument("config", type=Path, help="Config YAML path")
    args = parser.parse_args()

    config = load_config(args.config)
    prep = config.get("prep", {})
    if not prep.get("align_nodes", False):
        print("prep.align_nodes is false: skipping node alignment.")
        return

    selection = resolve_selection(config)
    if not selection:
        print("ERROR: no prep.align_selection or ligand.grafting.superimpose_selection "
              "found in config.", file=sys.stderr)
        sys.exit(1)

    project_root = resolve_project_root()
    structures = project_root / args.path_root / "SMwST" / "inputs" / "structures"
    backup = structures.parent / "structures_prealign_backup"
    num_nodes = config["smwst"]["num_images"]

    print(f"Aligning {num_nodes} nodes in {structures}")
    print(f"  selection: {selection}")
    print(f"  backup:    {backup}")
    residuals = align_all_nodes(
        structures, num_nodes, selection, reference_idx=0, backup_dir=backup
    )
    max_resid = max(residuals.values())
    print(f"Done. Max core-fit residual to node_00: {max_resid:.3f} Å")
    if max_resid > 2.0:
        print(f"WARNING: max core-fit residual {max_resid:.3f} Å > 2.0; "
              f"check the alignment selection.", file=sys.stderr)


if __name__ == "__main__":
    main()
