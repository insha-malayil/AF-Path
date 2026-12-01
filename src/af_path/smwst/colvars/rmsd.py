"""RMSD colvars writer -- RMSD-based CVs for NAMD.

Generates NAMD colvars configuration files using the ``rmsd`` colvar
component. Each CV measures the Ca RMSD to a reference structure
(e.g., one of the two endpoint crystal structures).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from . import anchor_lines, require_n_residues


def write_colvars_config(
    node_idx: int,
    centers: Sequence[float],
    output_path: Union[str, Path],
    config: dict,
    **kwargs,
) -> None:
    """Write a NAMD colvars config file for one string image (RMSD CVs).

    Each CV is defined as an ``rmsd`` colvar component with
    ``refPositionsFile`` pointing to a Ca-only reference PDB.

    Force constants are set to 0.0 (the NAMD script controls ramping).

    Parameters
    ----------
    node_idx    : image index (for naming / comments)
    centers     : one RMSD value per CV (e.g. [rmsd_<A>, rmsd_<B>]), current string position
    output_path : where to write the file
    config      : parsed config.yaml dict
    **kwargs    : optional overrides:
        refs_dir     : directory containing reference PDBs (required)
        traj_freq    : colvars trajectory output frequency (default 500)
        restart_freq : colvars restart output frequency (default 5000)
        anchor_ref_pdb       : absolute path to crystal reference PDB for endpoint
                               anchoring. When None (interior nodes), no anchor block.
        anchor_force_constant: force constant for the anchor RMSD restraint (default 5.0)
    """
    traj_freq = kwargs.get("traj_freq", 500)
    restart_freq = kwargs.get("restart_freq", 5000)
    anchor_ref_pdb = kwargs.get("anchor_ref_pdb", None)
    anchor_force_constant = kwargs.get("anchor_force_constant", 5.0)

    cv_names = config["cv"]["names"]
    n_residues = require_n_residues(config)

    # Resolve reference PDB directory
    refs_dir = kwargs.get("refs_dir", None)
    if refs_dir is None:
        raise ValueError(
            "refs_dir must be provided via kwargs for RMSD colvars writer."
        )
    refs_dir = Path(refs_dir)

    # Map CV names to reference PDB filenames: rmsd_<state> -> ref_<state>_ca.pdb
    ref_pdb_map = {}
    for cv_name in cv_names:
        suffix = cv_name.replace("rmsd_", "")
        ref_pdb_map[cv_name] = str(refs_dir / f"ref_{suffix}_ca.pdb")

    lines: list[str] = []
    lines.append(f"# Colvars configuration for string image {node_idx}")
    lines.append("# RMSD-based CVs")
    lines.append(f"colvarsTrajFrequency {traj_freq}")
    lines.append(f"colvarsRestartFrequency {restart_freq}")
    lines.append("")

    # --- Colvar definitions ---
    for cv_name in cv_names:
        ref_pdb = ref_pdb_map[cv_name]

        lines.append("colvar {")
        lines.append(f"  name {cv_name}")
        lines.append("  rmsd {")
        lines.append("    atoms {")
        lines.append("      psfSegID PROT")
        lines.append(f"      atomNameResidueRange CA 1-{n_residues}")
        lines.append("    }")
        lines.append(f"    refPositionsFile {ref_pdb}")
        lines.append("  }")
        lines.append("}")
        lines.append("")

    # --- Harmonic bias blocks ---
    for cv_idx, cv_name in enumerate(cv_names):
        bias_name = f"restraint_{cv_name}"
        lines.append("harmonic {")
        lines.append(f"  name {bias_name}")
        lines.append(f"  colvars {cv_name}")
        lines.append(f"  centers {centers[cv_idx]:.10f}")
        lines.append("  forceConstant 0.0000")
        lines.append("}")
        lines.append("")

    # --- Endpoint anchor: CA RMSD to crystal reference ---
    if anchor_ref_pdb is not None:
        lines.extend(anchor_lines(n_residues, anchor_ref_pdb, anchor_force_constant))

    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
