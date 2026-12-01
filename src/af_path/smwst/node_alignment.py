"""Rigid alignment of SMwST node structures to a common reference frame.

Run before solvation-box determination so that nodes coming from non-pre-aligned
sources (e.g. AlphaFold coordinate frames) share one tight bounding box. The
alignment is a single rigid-body superposition over a CORE Cα selection, applied
to ALL atoms of each node, so a ligand grafted into a node moves rigidly with
its protein and its pose is preserved exactly.

Every downstream collective variable (geometric angles, Cα-RMSD endpoint anchors,
rmsd-to-image) is internal / alignment-invariant, so this repositioning changes no
CV value and no PMF; it changes only how much solvent surrounds each node.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.analysis import align as mda_align


def align_node_to_reference(
    node_pdb: str | Path,
    reference: "mda.Universe",
    output_pdb: str | Path,
    selection: str,
) -> float:
    """Rigidly align one node onto ``reference`` over ``selection``.

    The best-fit transform of the node's ``selection`` atoms onto the reference's
    ``selection`` atoms is applied to ALL atoms of the node; the result is written
    to ``output_pdb``. Returns the post-fit RMSD (Å) over the selection.
    """
    u_node = mda.Universe(str(node_pdb))
    _old_rmsd, new_rmsd = mda_align.alignto(u_node, reference, select=selection)
    u_node.atoms.write(str(output_pdb))
    return float(new_rmsd)


def align_all_nodes(
    structures_dir: str | Path,
    num_nodes: int,
    selection: str,
    reference_idx: int = 0,
    backup_dir: str | Path | None = None,
) -> dict[int, float]:
    """Align ``node_00``..``node_{num_nodes-1}`` onto ``node_{reference_idx}``.

    Originals are copied to ``backup_dir`` (if given) before being overwritten in
    place. Returns ``{node_idx: core_fit_residual_angstrom}``.

    Raises ``FileExistsError`` if ``backup_dir`` already contains ``node_*.pdb``
    files. On a second run, overwriting that backup would replace the true
    pre-alignment originals with already-aligned structures.
    """
    structures_dir = Path(structures_dir)
    ref_pdb = structures_dir / f"node_{reference_idx:02d}.pdb"
    if not ref_pdb.exists():
        raise FileNotFoundError(f"Reference node PDB not found: {ref_pdb}")

    reference = mda.Universe(str(ref_pdb))  # loaded once from the original; never modified

    if backup_dir is not None:
        backup_dir = Path(backup_dir)
        existing = sorted(backup_dir.glob("node_*.pdb")) if backup_dir.exists() else []
        if existing:
            raise FileExistsError(
                f"Backup dir already contains {len(existing)} node PDB(s): {backup_dir}. "
                f"Refusing to overwrite: structures/ may already be aligned, and clobbering "
                f"the backup would lose the pre-alignment originals. To re-run, regenerate "
                f"structures/ (re-graft from Node_Selection) and remove the backup dir first."
            )
        backup_dir.mkdir(parents=True, exist_ok=True)

    residuals: dict[int, float] = {}
    for i in range(num_nodes):
        node_pdb = structures_dir / f"node_{i:02d}.pdb"
        if not node_pdb.exists():
            raise FileNotFoundError(f"Node PDB not found: {node_pdb}")
        if backup_dir is not None:
            shutil.copy2(node_pdb, backup_dir / node_pdb.name)
        residuals[i] = align_node_to_reference(node_pdb, reference, node_pdb, selection)
    return residuals
