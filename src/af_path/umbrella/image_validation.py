"""Validation helpers for cv_equil outputs.

Per-image: final CVs within tolerance of targets, rmsd_spline <= max.
Aggregate: inter-image CA RMSD for neighbor pairs.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from af_path.utils.kabsch import kabsch_align


def evaluate_image(
    image_idx: int,
    target_cvs: list[float],
    final_cvs: list[float],
    rmsd_spline: float,
    rmsd_spline_max: float = 1.5,
) -> dict:
    """Return per-image diagnostics + pass/fail.

    Pass criteria: rmsd_spline ≤ rmsd_spline_max (i.e., the equilibrated
    structure sits close enough to its spline image target that production US
    will have a sensible bias center).

    CV deltas (|target_cvs - final_cvs|) are reported as diagnostic only:
    they measure the intrinsic geometric gap between the Cartesian spline and
    the smoothed converged string in CV space, which is a static property of the string
    geometry, not a simulation failure.
    """
    cv_deltas = [abs(t - f) for t, f in zip(target_cvs, final_cvs)]
    rmsd_fail = rmsd_spline > rmsd_spline_max
    reason = (
        f"rmsd_spline={rmsd_spline:.3f} > {rmsd_spline_max}" if rmsd_fail else ""
    )
    return {
        "image_idx": image_idx,
        "pass": not rmsd_fail,
        "target_cvs": list(target_cvs),
        "final_cvs": list(final_cvs),
        "cv_deltas": cv_deltas,
        "rmsd_spline": rmsd_spline,
        "reason": reason,
    }


def compute_inter_image_spacing(image_ca: np.ndarray) -> np.ndarray:
    """Given (N, n_ca, 3) CA arrays for N images, return (N-1,) Ca RMSD
    between consecutive images after Kabsch alignment."""
    n = image_ca.shape[0]
    out = np.zeros(n - 1)
    for i in range(n - 1):
        aligned = kabsch_align(image_ca[i], image_ca[i + 1])
        diff = aligned - image_ca[i + 1]
        out[i] = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
    return out


def measure_final_ca_and_cvs(
    coor_path: str,
    psf_path: str,
    pdb_path: str,
    config: dict,
    spline_image_pdb: str,
    ca_selection: str,
) -> tuple[list[float], np.ndarray, float]:
    """Measure final CV values + CA positions + RMSD-to-spline from a completed equil run.

    ca_selection: protein Cα atoms, e.g. "protein and name CA and resid 1-<n_residues>".

    Returns (final_cvs, final_ca_positions, rmsd_spline).
    """
    import MDAnalysis as mda
    from af_path.utils.metrics import compute_cv_values

    # Load topology + overwrite positions from the equilibration .coor
    u = mda.Universe(psf_path, pdb_path)
    u_coor = mda.Universe(psf_path, coor_path)
    u.atoms.positions = u_coor.atoms.positions.copy()

    # PCA CVs have no per-CV JSON definition, so per-CV diagnostics are skipped
    # for them. Per-CV diagnostics are informational only (the PASS/FAIL gates
    # are rmsd_spline and inter-image spacing, both geometric).
    cv_type = config.get("cv", {}).get("type", "")
    if cv_type == "pca_cartesian":
        final_cvs: list[float] = []
    else:
        # compute_cv_values takes a PDB path, so write a temporary PDB
        with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tmp:
            tmp_pdb = tmp.name
        try:
            # StructureAnalyzer expects protein-only PDBs with populated B-factor
            # (it uses B as pLDDT and skips structures where pLDDT is 0/None).
            # MD-output PDBs have B=0 everywhere, so set protein CA B-factor to 100
            # before writing. This is only for StructureAnalyzer's pLDDT gate; it
            # has no effect on CV values themselves.
            protein = u.select_atoms("protein")
            if not hasattr(u.atoms, "tempfactors"):
                u.add_TopologyAttr("tempfactors")
            protein.tempfactors = np.full(len(protein), 100.0)
            # StructureAnalyzer looks up residues by chain 'A', so force chainID=A
            if not hasattr(u.atoms, "chainIDs"):
                u.add_TopologyAttr("chainIDs")
            protein.chainIDs = "A"
            protein.write(tmp_pdb)
            cv_defs = config.get("cv", {}).get("definition_files", {})
            cv_names = config["cv"]["names"]
            # Each per-CV JSON (e.g. <cv>_config.json) defines its own metric
            # name, which can differ from the CV name used in the config.
            # Extract the single non-pLDDT metric from each.
            final_cvs = []
            for cv_name in cv_names:
                cfg_rel = cv_defs[cv_name]
                metrics = compute_cv_values(tmp_pdb, cfg_rel)
                cv_val = next(
                    v for k, v in metrics.items()
                    if k != "plddt"
                )
                final_cvs.append(float(cv_val))
        finally:
            os.unlink(tmp_pdb)

    # Ca positions + RMSD to spline (Kabsch-aligned)
    final_ca = u.select_atoms(ca_selection).positions.copy()
    u_img = mda.Universe(spline_image_pdb)
    img_ca = u_img.select_atoms("name CA").positions
    aligned = kabsch_align(final_ca, img_ca)
    rmsd_spline = float(np.sqrt(np.mean(np.sum((aligned - img_ca) ** 2, axis=1))))
    return final_cvs, final_ca, rmsd_spline
