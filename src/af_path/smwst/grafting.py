"""Graft a ligand onto node PDB structures for holo simulations.

``graft_ligand_from_reference`` (used by scripts/SMwST/prep/00_stage_nodes.py --graft-ligand)
takes the ligand from the fixed reference holo PDB ``ligand.source_pdb`` and places it on one
apo node, aligned on the superimpose selection. It grafts every node; the seed node N-1
keeps this pose and propagation_prep.py re-grafts nodes N-2 .. 0.

``graft_ligand_from_complex`` (used by scripts/SMwST/prep/propagation_prep.py) takes the ligand
from a relaxed neighboring-node complex and places it on one apo node, aligned on the
superimpose selection.

Both use MDAnalysis.

Config fields used::

    ligand:
      source_pdb: "reference/<system>/holo/<reference>.pdb"   # graft_ligand_from_reference only
      resname: "LIG"
      resid: <ligand resid>
      grafting:
        superimpose_selection: "protein and name CA and resid <core ranges>"
"""
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.analysis import align as mda_align


def _graft_mdanalysis(node_pdb: Path, ref_pdb: Path, output_pdb: Path,
                      superimpose_sel: str, ligand_sel: str) -> dict:
    """Reference graft (MDAnalysis): place the ligand of a fixed reference holo PDB
    onto an apo protein node.

    The reference is superimposed onto the node by ``superimpose_sel``, so the node
    keeps its original coordinate frame and the reference ligand lands in it. The
    node (all atoms, original coordinates) and the aligned ligand are written.

    Returns a small dict of QC numbers (CORE-align RMSD, ligand atom count).
    """
    u_node = mda.Universe(str(node_pdb))
    u_ref = mda.Universe(str(ref_pdb))

    # alignto transforms the mobile (first argument, the reference) in place and
    # returns (rmsd_before, rmsd_after).
    _, rmsd_after = mda_align.alignto(u_ref, u_node, select=superimpose_sel)

    ligand_atoms = u_ref.select_atoms(ligand_sel)
    if len(ligand_atoms) == 0:
        raise ValueError(
            f"No ligand atoms found with selection '{ligand_sel}' in {ref_pdb}"
        )

    merged = mda.Merge(u_node.select_atoms("all"), ligand_atoms)
    merged.atoms.write(str(output_pdb))
    return {"core_align_rmsd": float(rmsd_after), "n_ligand_atoms": int(len(ligand_atoms))}


def _graft_from_complex_mdanalysis(
    node_pdb: Path, source_psf: Path, source_coords: Path, output_pdb: Path,
    superimpose_sel: str, ligand_sel: str, source_format: str | None = None,
) -> dict:
    """Propagation graft (MDAnalysis): transplant the ligand from a RELAXED
    source complex onto an apo protein node.

    The ligand is taken from ``source_psf`` + ``source_coords`` (node *i+1*'s
    equilibrated cv_equil output), not from a fixed reference holo PDB, so the
    pose carried down the path is the *relaxed* one, not the crystal pose.

    The source (which includes water/ions) is aligned onto the node by
    ``superimpose_sel`` (CORE Cα), so the relaxed ligand lands in the node's
    coordinate frame relative to CORE. Only the protein (apo node) and the
    source ligand are written; source water/ions are discarded.

    Returns a small dict of QC numbers (CORE-align RMSD, ligand atom count).
    """
    u_node = mda.Universe(str(node_pdb))
    if source_format:
        u_src = mda.Universe(str(source_psf), str(source_coords), format=source_format)
    else:
        u_src = mda.Universe(str(source_psf), str(source_coords))

    # Align the source complex onto the apo node by CORE Cα (mobile = source),
    # so the ligand is expressed in the node's frame. alignto transforms the
    # mobile in place and returns (rmsd_before, rmsd_after).
    _, rmsd_after = mda_align.alignto(u_src, u_node, select=superimpose_sel)

    ligand_atoms = u_src.select_atoms(ligand_sel)
    if len(ligand_atoms) == 0:
        raise ValueError(
            f"No ligand atoms found with selection '{ligand_sel}' in {source_psf}"
        )

    merged = mda.Merge(u_node.select_atoms("all"), ligand_atoms)
    merged.atoms.write(str(output_pdb))
    return {"core_align_rmsd": float(rmsd_after), "n_ligand_atoms": int(len(ligand_atoms))}


def reference_ligand_pdb(config: dict, project_root: Path) -> Path:
    """Return ``ligand.source_pdb`` as an existing absolute path (relative paths are
    taken from ``project_root``)."""
    source_pdb = config.get("ligand", {}).get("source_pdb")
    if not source_pdb:
        raise ValueError("ligand.source_pdb is missing or empty in the config")
    ref_pdb = Path(source_pdb)
    if not ref_pdb.is_absolute():
        ref_pdb = Path(project_root) / ref_pdb
    ref_pdb = ref_pdb.resolve()
    if not ref_pdb.exists():
        raise FileNotFoundError(f"Reference holo PDB not found: {ref_pdb}")
    return ref_pdb


def graft_ligand_from_reference(
    node_pdb: Path, output_pdb: Path, config: dict, project_root: Path,
) -> dict:
    """Public single-node reference graft. Reads the reference holo PDB, ligand
    selection and CORE selection from the holo ``config`` (the ``ligand.source_pdb``,
    ``ligand.resname``, ``ligand.resid`` and ``ligand.grafting.superimpose_selection``
    fields), grafts the reference ligand onto ``node_pdb``, writes ``output_pdb``, and
    returns QC numbers.
    """
    ref_pdb = reference_ligand_pdb(config, project_root)
    lig_cfg = config.get("ligand") or {}
    resname = lig_cfg.get("resname")
    resid = lig_cfg.get("resid", None)
    superimpose_sel = (lig_cfg.get("grafting") or {}).get("superimpose_selection")
    if not resname or not superimpose_sel:
        raise ValueError("ligand.resname and ligand.grafting.superimpose_selection are "
                         "required to graft the reference ligand")
    ligand_sel_parts = []
    if resname:
        ligand_sel_parts.append(f"resname {resname}")
    if resid is not None:
        ligand_sel_parts.append(f"resid {resid}")
    ligand_sel = " and ".join(ligand_sel_parts) if ligand_sel_parts else f"resname {resname}"

    return _graft_mdanalysis(
        Path(node_pdb), ref_pdb, Path(output_pdb), superimpose_sel, ligand_sel,
    )


def graft_ligand_from_complex(
    node_pdb: Path, source_psf: Path, source_coords: Path, output_pdb: Path,
    config: dict, source_format: str | None = None,
) -> dict:
    """Single-node propagation graft. Reads the superposition and ligand
    selections from the holo ``config`` (the ``ligand.resname``, ``ligand.resid``
    and ``ligand.grafting.superimpose_selection`` fields),
    grafts node *i*'s ligand from a relaxed source complex, writes ``output_pdb``,
    and returns QC numbers.

    The serial propagation driver calls this once per node with
    ``source_*`` = node *i+1*'s ``node_NN_ion.psf`` + ``node_NN_cveq*.coor``.
    """
    lig_cfg = config.get("ligand", {})
    resname = lig_cfg.get("resname", "LIG")
    resid = lig_cfg.get("resid", None)
    superimpose_sel = lig_cfg.get("grafting", {}).get(
        "superimpose_selection", "protein and name CA"
    )
    ligand_sel_parts = [f"resname {resname}"]
    if resid is not None:
        ligand_sel_parts.append(f"resid {resid}")
    ligand_sel = " and ".join(ligand_sel_parts)

    # Auto-detect NAMD binary restart coordinates by extension.
    if source_format is None and str(source_coords).endswith((".coor", ".restart.coor")):
        source_format = "NAMDBIN"

    return _graft_from_complex_mdanalysis(
        Path(node_pdb), Path(source_psf), Path(source_coords), Path(output_pdb),
        superimpose_sel, ligand_sel, source_format=source_format,
    )
