"""PCA colvars writer -- eigenvector-based CVs for NAMD.

Generates NAMD colvars configuration files using the ``eigenvector`` colvar
component. Each principal component is defined as a dot product of the
Kabsch-aligned displacement from the mean structure with the corresponding
PCA eigenvector.

The PCA model must be loaded before calling write_colvars_config, either
via set_pca_model() or by passing a pre-loaded cache through kwargs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from . import anchor_lines, require_n_residues


# ---------------------------------------------------------------------------
# Module-level PCA model cache
# ---------------------------------------------------------------------------

_PCA_MODEL_CACHE: Optional[dict] = None
CV_NAMES: List[str] = []


def set_pca_model(model_path: Union[str, Path]) -> dict:
    """Load PCA model and set module-level CV metadata.

    Parameters
    ----------
    model_path : path to pca_model.npz containing:
        - components: (N_PCs, 3*N_atoms) PCA eigenvectors
        - mean: (3*N_atoms,) mean coordinate vector
        - explained_variance_ratio: (N_PCs,)

    Returns
    -------
    dict -- the loaded model cache
    """
    global _PCA_MODEL_CACHE, CV_NAMES

    _PCA_MODEL_CACHE = dict(np.load(Path(model_path)))
    n_pcs = _PCA_MODEL_CACHE["components"].shape[0]
    CV_NAMES = [f"PC{i + 1}" for i in range(n_pcs)]
    return _PCA_MODEL_CACHE


def _write_eigenvector_pdb(
    vec: np.ndarray,
    ref_pdb_path: str,
    output_path: str,
) -> None:
    """Write a PDB file storing eigenvector components as (X, Y, Z) coords.

    NAMD's ``eigenvector`` colvar component can read the vector from a PDB
    file via the ``vectorFile`` keyword.  The PDB must have the same atom
    layout as the reference, but with eigenvector components in the
    coordinate columns (X, Y, Z).

    Parameters
    ----------
    vec        : (3*N_atoms,) array -- one PCA eigenvector
    ref_pdb_path : path to the mean CA PDB (defines atom layout)
    output_path  : where to write the eigenvector PDB
    """
    n_atoms = len(vec) // 3
    vec3 = vec.reshape(n_atoms, 3)

    with open(ref_pdb_path) as f:
        ref_lines = f.readlines()

    out_lines = []
    atom_idx = 0
    for line in ref_lines:
        if line.startswith(("ATOM", "HETATM")):
            if atom_idx >= n_atoms:
                raise ValueError(
                    f"Reference PDB has more atoms than eigenvector "
                    f"({n_atoms} atoms expected)."
                )
            x, y, z = vec3[atom_idx]
            # PDB fixed-width: cols 31-38 X(8.3f), 39-46 Y(8.3f), 47-54 Z(8.3f)
            new_line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
            out_lines.append(new_line)
            atom_idx += 1
        else:
            out_lines.append(line)

    if atom_idx != n_atoms:
        raise ValueError(
            f"Reference PDB has {atom_idx} atoms but eigenvector has {n_atoms}."
        )

    with open(output_path, "w") as f:
        f.writelines(out_lines)


def write_colvars_config(
    node_idx: int,
    centers: Sequence[float],
    output_path: Union[str, Path],
    config: dict,
    **kwargs,
) -> None:
    """Write a NAMD colvars config file for one string image (PCA CVs).

    Each PCA CV uses the ``eigenvector`` colvar component, which computes::

        value = dot(aligned_coords - ref_coords, eigenvector)

    NAMD performs Kabsch alignment to the mean before computing
    displacements, making the CV translationally and rotationally
    invariant.

    Force constants are set to 0.0 (the NAMD script controls ramping).

    Parameters
    ----------
    node_idx    : image index (for naming / comments)
    centers     : [PC1, PC2, ..., PCN] current string position
    output_path : where to write the file
    config      : parsed config.yaml dict
    **kwargs    : optional overrides:
        pca_model_cache : dict from np.load() (avoids reloading)
        cv_names        : list of CV names (default: module-level CV_NAMES)
        mean_ca_pdb     : path to mean CA PDB for refPositionsFile
        traj_freq       : colvars trajectory output frequency (default 500)
        restart_freq    : colvars restart output frequency (default 5000)
        anchor_ref_pdb       : absolute path to crystal reference PDB for endpoint
                               anchoring. When None (interior nodes), no anchor block.
        anchor_force_constant: force constant for the anchor RMSD restraint (default 5.0)
    """
    traj_freq = kwargs.get("traj_freq", 500)
    restart_freq = kwargs.get("restart_freq", 5000)
    anchor_ref_pdb = kwargs.get("anchor_ref_pdb", None)
    anchor_force_constant = kwargs.get("anchor_force_constant", 5.0)

    # Resolve PCA model
    pca_cache = kwargs.get("pca_model_cache", _PCA_MODEL_CACHE)
    if pca_cache is None:
        raise RuntimeError(
            "PCA model not loaded. Call set_pca_model() or pass "
            "pca_model_cache via kwargs."
        )

    components = pca_cache["components"]  # (N_PCs, 3*N_atoms)
    n_pcs = components.shape[0]

    # Resolve CV names
    cv_names = kwargs.get("cv_names", CV_NAMES if CV_NAMES else [f"PC{i + 1}" for i in range(n_pcs)])

    # Resolve mean CA PDB path
    mean_ca_pdb = kwargs.get("mean_ca_pdb", None)
    if mean_ca_pdb is None:
        raise ValueError(
            "mean_ca_pdb must be provided via kwargs for PCA colvars writer."
        )

    # Number of residues for the atom range
    n_residues = require_n_residues(config)

    lines: list[str] = []
    lines.append(f"# Colvars configuration for string image {node_idx}")
    lines.append(f"# PCA-based CVs ({n_pcs} principal components)")
    lines.append("# NAMD eigenvector component -- direct PCA projection")
    lines.append(f"colvarsTrajFrequency {traj_freq}")
    lines.append(f"colvarsRestartFrequency {restart_freq}")
    lines.append("")

    # Write eigenvector PDB files (once per PC, stored next to mean_ca.pdb)
    refs_dir = str(Path(mean_ca_pdb).parent)
    eigvec_pdbs: list[str] = []
    for pc_idx in range(n_pcs):
        pc_name = cv_names[pc_idx].lower()  # e.g. "pc1"
        eigvec_pdb = os.path.join(refs_dir, f"{pc_name}_eigvec.pdb")
        _write_eigenvector_pdb(components[pc_idx], mean_ca_pdb, eigvec_pdb)
        eigvec_pdbs.append(eigvec_pdb)

    for pc_idx in range(n_pcs):
        pc_name = cv_names[pc_idx]
        eigvec_pdb = eigvec_pdbs[pc_idx]

        lines.append("colvar {")
        lines.append(f"  name {pc_name}")
        lines.append("  eigenvector {")
        lines.append("    atoms {")
        lines.append("      psfSegID PROT")
        lines.append(f"      atomNameResidueRange CA 1-{n_residues}")
        lines.append("    }")
        lines.append(f"    refPositionsFile {mean_ca_pdb}")
        lines.append(f"    vectorFile {eigvec_pdb}")
        lines.append("  }")
        lines.append("}")
        lines.append("")

        # Harmonic bias
        bias_name = f"restraint_{pc_name}"
        lines.append("harmonic {")
        lines.append(f"  name {bias_name}")
        lines.append(f"  colvars {pc_name}")
        lines.append(f"  centers {centers[pc_idx]:.10f}")
        lines.append("  forceConstant 0.0000")
        lines.append("}")
        lines.append("")

    # --- Endpoint anchor: CA RMSD to crystal reference ---
    if anchor_ref_pdb is not None:
        lines.extend(anchor_lines(n_residues, anchor_ref_pdb, anchor_force_constant))

    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
